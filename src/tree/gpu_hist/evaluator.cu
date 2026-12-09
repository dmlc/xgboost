/**
 * Copyright 2022-2026, XGBoost Contributors
 *
 * @brief Some components of GPU Hist evaluator, this file only exist to reduce nvcc
 *        compilation time.
 */
#include <thrust/copy.h>       // for copy_if
#include <thrust/for_each.h>   // for for_each
#include <thrust/logical.h>    // for any_of
#include <thrust/sort.h>       // for stable_sort
#include <thrust/transform.h>  // for transform

#include <cuda/std/tuple>  // for make_tuple, get, tuple
#include <memory>          // for make_unique

#include "../../common/cuda_compat.cuh"   // for CUDA compatibility
#include "../../common/cuda_context.cuh"  // for CUDAContext
#include "../../common/device_helpers.cuh"
#include "evaluate_splits.cuh"

namespace xgboost::tree {
void GPUHistEvaluator::Reset(Context const *ctx, common::Span<std::uint32_t const> feature_segments,
                             bst_bin_t n_total_bins, common::Span<FeatureType const> feature_types,
                             bool has_categorical, TrainParam const &param,
                             bst_target_t n_targets) {
  CHECK_GT(feature_segments.size(), 0);
  CHECK_GT(n_targets, 0);
  auto n_features = static_cast<bst_feature_t>(feature_segments.size() - 1);
  this->interaction_constraints_.Reset(ctx, param, n_features);
  this->tree_evaluator_ =
      std::make_unique<TreeEvaluator>(param, n_features, ctx->Device(), n_targets);
  this->feature_idx_.clear();
  if (!has_categorical || feature_types.empty()) {
    return;
  }

  auto feature_it = dh::make_counting_iterator<bst_feature_t>(0);
  auto max_cat_to_onehot = param.max_cat_to_onehot;
  bool has_partition_splits =
      thrust::any_of(ctx->CUDACtx()->CTP(), feature_it, feature_it + n_features,
                     [=] XGBOOST_DEVICE(bst_feature_t fidx) {
                       if (!common::IsCat(feature_types, fidx)) {
                         return false;
                       }
                       auto n_cats = feature_segments[fidx + 1] - feature_segments[fidx];
                       return n_cats > 0 && !common::UseOneHot(n_cats, max_cat_to_onehot);
                     });
  if (has_partition_splits) {
    this->feature_idx_.resize(n_total_bins);
    auto it = dh::make_counting_iterator<bst_bin_t>(0);
    thrust::transform(ctx->CUDACtx()->CTP(), it, it + n_total_bins, this->feature_idx_.begin(),
                      [=] XGBOOST_DEVICE(bst_bin_t bin) -> bst_feature_t {
                        return dh::SegmentId(feature_segments, bin);
                      });
  }
}

// Sort the bins of partition-based features by the projected score, see the CPU
// implementation for details. The result is node-local bin indices.
common::Span<bst_bin_t const> GPUHistEvaluator::SortHistogram(
    Context const *ctx, common::Span<EvaluateSplitInputs const> d_inputs,
    EvaluateSplitSharedInputs const &shared_inputs) {
  if (this->feature_idx_.empty()) {
    return {};
  }
  std::size_t n_total_bins = shared_inputs.n_total_bins_per_target;
  std::size_t n = d_inputs.size() * n_total_bins;
  // Only partition bins are written, and each sort recomputes them.
  this->sorted_idx_.clear();
  this->sorted_idx_.resize(n);
  auto shared = shared_inputs;

  auto it = dh::make_counting_iterator<std::size_t>(0ul);
  auto d_feature_idx = dh::ToSpan(this->feature_idx_);
  auto masks = interaction_constraints_.FeatureMasks();
  dh::TemporaryArray<std::size_t> partition_bins(n);  // bins that are part of partition-based split
  auto partition_end = thrust::copy_if(ctx->CUDACtx()->CTP(), it, it + n, partition_bins.data(),
                                       [=] XGBOOST_DEVICE(std::size_t i) {
                                         // The % maps index back to node-local
                                         auto fidx = d_feature_idx[i % n_total_bins];
                                         return shared.FeatSplitKind(fidx) ==
                                                    SplitKind::kPartition &&
                                                masks.Allows(d_inputs[i / n_total_bins].parent,
                                                             fidx);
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
    double score = 0;
    auto n_split_targets = shared.Targets();
    for (bst_target_t t = 0; t < n_split_targets; ++t) {
      auto rounding = shared.roundings[t];
      auto child = rounding.ToFloatingPoint(input.histogram[t * n_total_bins + bin_idx]);
      if (n_split_targets == 1) {
        score = evaluator.CalcWeightCat(child);
      } else {
        // Project the child weight onto the parent weight.
        auto parent = rounding.ToFloatingPoint(input.parent_sum[t]);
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
