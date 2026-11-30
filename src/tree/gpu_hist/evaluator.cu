/**
 * Copyright 2022-2026, XGBoost Contributors
 *
 * @brief Some components of GPU Hist evaluator, this file only exist to reduce nvcc
 *        compilation time.
 */
#include <thrust/copy.h>      // for copy_if
#include <thrust/for_each.h>  // for for_each
#include <thrust/logical.h>   // for any_of
#include <thrust/sort.h>      // for stable_sort

#include <cuda/std/tuple>  // for make_tuple, get

#include "../../common/cuda_compat.cuh"   // for CUDA compatibility
#include "../../common/cuda_context.cuh"  // for CUDAContext
#include "../../common/device_helpers.cuh"
#include "../../common/hist_util.h"  // common::HistogramCuts
#include "evaluate_splits.cuh"
#include "xgboost/data.h"

namespace xgboost::tree {
void GPUHistEvaluator::Reset(Context const *ctx, common::HistogramCuts const &cuts,
                             common::Span<FeatureType const> ft, bst_feature_t n_features,
                             TrainParam const &param) {
  param_ = param;
  tree_evaluator_ = TreeEvaluator{param, n_features, ctx->Device(), 1u};
  has_categoricals_ = cuts.HasCategorical();
  need_sort_histogram_ = false;
  feature_idx_.resize(0);  // The cuts can change between trees.
  if (cuts.HasCategorical()) {
    auto ptrs = cuts.cut_ptrs_.ConstDeviceSpan();
    auto beg = dh::make_counting_iterator<size_t>(1ul);
    auto end = dh::make_counting_iterator<size_t>(ptrs.size());
    auto to_onehot = param.max_cat_to_onehot;
    // This condition avoids sort-based split function calls if the users want
    // onehot-encoding-based splits.
    // For some reason, any_of adds 1.5 minutes to compilation time for CUDA 11.x.
    need_sort_histogram_ =
        thrust::any_of(ctx->CUDACtx()->CTP(), beg, end, [=] XGBOOST_DEVICE(size_t i) {
          auto idx = i - 1;
          if (common::IsCat(ft, idx)) {
            auto n_bins = ptrs[i] - ptrs[idx];
            bool use_sort = !common::UseOneHot(n_bins, to_onehot);
            return use_sort;
          }
          return false;
        });

    node_categorical_storage_size_ =
        common::CatBitField::ComputeStorageSize(cuts.MaxCategory() + 1);
    CHECK_NE(node_categorical_storage_size_, 0);
    split_cats_.resize(node_categorical_storage_size_);
    h_split_cats_.resize(node_categorical_storage_size_);
    dh::safe_cuda(cudaMemsetAsync(split_cats_.data().get(), '\0',
                                  split_cats_.size() * sizeof(CatST), ctx->CUDACtx()->Stream()));
  }
  device_ = ctx->Device();
}

// Sort partition-based features by category weight. The result is node-local bin indices.
common::Span<bst_bin_t const> GPUHistEvaluator::SortHistogram(
    Context const *ctx, common::Span<EvaluateSplitInputs const> d_inputs,
    EvaluateSplitSharedInputs const &shared_inputs) {
  std::size_t n_total_bins = shared_inputs.feature_values.size();
  std::size_t n = d_inputs.size() * n_total_bins;
  this->sorted_idx_.resize(n);
  auto shared = shared_inputs;

  auto it = dh::make_counting_iterator<std::size_t>(0ul);
  if (this->feature_idx_.empty()) {
    // Cache the feature index of each bin.
    this->feature_idx_.resize(n_total_bins);
    thrust::transform(ctx->CUDACtx()->CTP(), it, it + n_total_bins, this->feature_idx_.begin(),
                      [=] XGBOOST_DEVICE(std::size_t i) -> bst_feature_t {
                        return dh::SegmentId(shared.feature_segments, i);
                      });
  }
  auto d_feature_idx = dh::ToSpan(this->feature_idx_);
  dh::TemporaryArray<std::size_t> partition_bins(n);  // bins that are part of partition-based split
  auto partition_end = thrust::copy_if(ctx->CUDACtx()->CTP(), it, it + n, partition_bins.data(),
                                       [=] XGBOOST_DEVICE(std::size_t i) {
                                         // The % maps index back to node-local
                                         return shared.IsPartition(d_feature_idx[i % n_total_bins]);
                                       });
  auto partition_n = std::distance(partition_bins.data(), partition_end);
  auto d_partition_bins = dh::ToSpan(partition_bins).subspan(0, partition_n);

  using SortPair = cuda::std::tuple<std::size_t, double>;
  dh::TemporaryArray<SortPair> keys(partition_n);
  auto d_keys = dh::ToSpan(keys);
  auto evaluator = this->GetEvaluator();
  thrust::for_each_n(ctx->CUDACtx()->CTP(), it, partition_n, [=] XGBOOST_DEVICE(std::size_t k) {
    auto global_bin_idx = d_partition_bins[k];
    auto const &input = d_inputs[global_bin_idx / n_total_bins];
    auto bin_idx = global_bin_idx % n_total_bins;
    common::Span<GradientQuantiser const, 1> roundings{&shared.rounding, 1};
    common::Span<GradientPairInt64 const, 1> parent_sum{&input.parent_sum, 1};
    double score = 0;
    auto n_split_targets = roundings.size();
    for (bst_target_t t = 0; t < n_split_targets; ++t) {
      auto rounding = roundings[t];
      auto child = rounding.ToFloatingPoint(input.gradient_histogram[t * n_total_bins + bin_idx]);
      if (n_split_targets == 1) {
        score = evaluator.CalcWeightCat(child);
      } else {
        // Project the child weight onto the parent weight.
        auto parent = rounding.ToFloatingPoint(parent_sum[t]);
        score += evaluator.CalcWeightCat(parent) * evaluator.CalcWeightCat(child);
      }
    }
    d_keys[k] = cuda::std::make_tuple(global_bin_idx, score);
  });
  // Sort an array segmented according to
  // - nodes
  // - features within each node
  // - scores within each feature
  thrust::stable_sort(ctx->CUDACtx()->CTP(), keys.data(), keys.data() + partition_n,
                      [=] XGBOOST_DEVICE(SortPair const &l, SortPair const &r) {
                        auto li = cuda::std::get<0>(l);
                        auto ri = cuda::std::get<0>(r);
                        auto l_node = li / n_total_bins;
                        auto r_node = ri / n_total_bins;
                        if (l_node != r_node) {
                          return l_node < r_node;
                        }
                        auto lfidx = d_feature_idx[li % n_total_bins];
                        auto rfidx = d_feature_idx[ri % n_total_bins];
                        if (lfidx != rfidx) {
                          return lfidx < rfidx;
                        }
                        return cuda::std::get<1>(l) < cuda::std::get<1>(r);
                      });
  auto sorted_idx = dh::ToSpan(this->sorted_idx_);
  thrust::for_each_n(ctx->CUDACtx()->CTP(), it, partition_n, [=] XGBOOST_DEVICE(std::size_t k) {
    // Map bin to its sorted idx.
    sorted_idx[d_partition_bins[k]] = cuda::std::get<0>(d_keys[k]) % n_total_bins;
  });
  return sorted_idx;
}
}  // namespace xgboost::tree
