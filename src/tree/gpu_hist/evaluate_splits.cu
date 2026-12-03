/**
 * Copyright 2020-2026, XGBoost Contributors
 */
#include <thrust/fill.h>  // for fill_n

#include <algorithm>                               // for :max
#include <cub/device/device_segmented_reduce.cuh>  // for DeviceSegmentedReduce
#include <cuda/std/functional>                     // for plus
#include <limits>                                  // for numeric_limits

#include "../../common/categorical.h"
#include "../../common/cuda_compat.cuh"   // for CUDA compatibility
#include "../../common/cuda_context.cuh"  // for CUDAContext
#include "../../common/nvtx_utils.h"      // for xgboost_NVTX_FN_RANGE
#include "../split_gain.h"                // for ThresholdLossChange
#include "evaluate_splits.cuh"
#include "expand_entry.cuh"
#include "histogram.cuh"  // for LoadGpair

namespace xgboost::tree {
// With constraints
XGBOOST_DEVICE float LossChangeMissing(const GradientPairInt64 &scan,
                                       const GradientPairInt64 &missing,
                                       const GradientPairInt64 &parent_sum, const EvalParam &param,
                                       bst_node_t nidx, bst_feature_t fidx,
                                       TreeEvaluator::SplitEvaluator<EvalParam> evaluator,
                                       bool &missing_left_out,  // NOLINT
                                       GradientQuantiser const &quantiser) {
  float missing_right_gain =
      evaluator.CalcSplitGain(param, nidx, fidx, quantiser.ToFloatingPoint(scan),
                              quantiser.ToFloatingPoint(parent_sum - scan));
  if (missing.GetQuantisedGrad() == 0 && missing.GetQuantisedHess() == 0) {
    // Without missing values both directions have the same gain, and a tie goes right. Skip the
    // second gain, the floating point evaluation is expensive.
    missing_left_out = false;
    return missing_right_gain;
  }
  const auto left_sum = scan + missing;
  float missing_left_gain =
      evaluator.CalcSplitGain(param, nidx, fidx, quantiser.ToFloatingPoint(left_sum),
                              quantiser.ToFloatingPoint(parent_sum - left_sum));

  missing_left_out = missing_left_gain > missing_right_gain;
  return missing_left_out ? missing_left_gain : missing_right_gain;
}

// This kernel uses block_size == warp_size. This is an unusually small block size for a cuda kernel
// - normally a larger block size is preferred to increase the number of resident warps on each SM
// (occupancy). In the below case each thread has a very large amount of work per thread relative to
// typical cuda kernels. Thus the SM can be highly utilised by a small number of threads. It was
// discovered by experiments that a small block size here is significantly faster. Furthermore,
// using only a single warp, synchronisation barriers are eliminated and broadcasts can be performed
// using warp intrinsics instead of slower shared memory.
template <int kBlockSize>
class EvaluateSplitAgent {
 public:
  using ArgMaxT = cub::KeyValuePair<std::uint32_t, float>;
  using BlockScanT = cub::BlockScan<GradientPairInt64, kBlockSize>;
  using MaxReduceT = cub::WarpReduce<ArgMaxT>;

  struct TempStorage {
    typename BlockScanT::TempStorage scan;
    typename MaxReduceT::TempStorage max_reduce;
  };

  const int fidx;
  const int nidx;
  const uint32_t gidx_begin;  // beginning bin
  const uint32_t gidx_end;    // end bin for i^th feature
  const dh::LDGIterator<float> feature_values;
  const GradientPairInt64 *node_histogram;
  TempStorage *temp_storage;
  const GradientQuantiser &rounding;
  const GradientPairInt64 parent_sum;
  const GradientPairInt64 missing;
  const EvalParam &param;
  const TreeEvaluator::SplitEvaluator<EvalParam> &evaluator;
  SumCallbackOp<GradientPairInt64> prefix_op;
  static float constexpr kNullGain = -std::numeric_limits<bst_float>::infinity();

  __device__ EvaluateSplitAgent(TempStorage *temp_storage, int fidx,
                                const EvaluateSplitInputs &inputs,
                                const EvaluateSplitSharedInputs &shared_inputs,
                                const TreeEvaluator::SplitEvaluator<EvalParam> &evaluator)
      : fidx(fidx),
        nidx(inputs.nidx),
        gidx_begin(__ldg(shared_inputs.feature_segments.data() + fidx)),
        gidx_end(__ldg(shared_inputs.feature_segments.data() + fidx + 1)),
        feature_values(shared_inputs.feature_values),
        node_histogram(inputs.histogram.data()),
        temp_storage(temp_storage),
        rounding(shared_inputs.roundings[0]),
        parent_sum(dh::LDGIterator<GradientPairInt64>(inputs.parent_sum.data())[0]),
        // A dense matrix has no missing value, skip the reduction over the feature.
        missing(shared_inputs.is_dense ? GradientPairInt64{} : parent_sum - ReduceFeature()),
        param(shared_inputs.param),
        evaluator(evaluator) {
    static_assert(kBlockSize == 32, "This kernel relies on the assumption block_size == warp_size");
  }
  __device__ GradientPairInt64 ReduceFeature() {
    GradientPairInt64 local_sum;
    for (auto idx = gidx_begin + threadIdx.x; idx < gidx_end; idx += kBlockSize) {
      local_sum += LoadGpair(node_histogram + idx);
    }
    return WarpSum(local_sum);
  }

  __device__ __forceinline__ void Numerical(DeviceSplitCandidate *best_split) {
    for (auto scan_begin = gidx_begin; scan_begin < gidx_end; scan_begin += kBlockSize) {
      bool thread_active = (scan_begin + threadIdx.x) < gidx_end;
      GradientPairInt64 bin = thread_active ? LoadGpair(node_histogram + scan_begin + threadIdx.x)
                                            : GradientPairInt64();
#if CUB_VERSION >= 200800
      BlockScanT(temp_storage->scan).ExclusiveScan(bin, bin, cuda::std::plus{}, prefix_op);
#else
      BlockScanT(temp_storage->scan).ExclusiveScan(bin, bin, cub::Sum{}, prefix_op);
#endif
      // Whether the gradient of missing values is put to the left side.
      bool missing_left = true;
      float gain = thread_active ? LossChangeMissing(bin, missing, parent_sum, param, nidx, fidx,
                                                     evaluator, missing_left, rounding)
                                 : kNullGain;
      // Find thread with best gain
      auto best = MaxReduceT(temp_storage->max_reduce).Reduce({threadIdx.x, gain}, cub::ArgMax());
      // This reduce result is only valid in thread 0
      // broadcast to the rest of the warp
      auto best_thread = __shfl_sync(dh::WarpFullMask(), best.key, 0);

      // Best thread updates the split
      if (threadIdx.x == best_thread) {
        // Use pointer from cut to indicate begin and end of bins for each feature.
        int split_gidx = (scan_begin + threadIdx.x) - 1;
        float fvalue = split_gidx < static_cast<int>(gidx_begin)
                           ? -std::numeric_limits<float>::infinity()
                           : feature_values[split_gidx];
        GradientPairInt64 left = missing_left ? bin + missing : bin;
        GradientPairInt64 right = parent_sum - left;
        best_split->Update(gain, missing_left ? kLeftDir : kRightDir, fvalue, fidx, left, right,
                           false);
      }

      __syncwarp();
    }
  }

  __device__ __forceinline__ void OneHot(DeviceSplitCandidate *best_split) {
    for (auto scan_begin = gidx_begin; scan_begin < gidx_end; scan_begin += kBlockSize) {
      bool thread_active = (scan_begin + threadIdx.x) < gidx_end;

      auto rest = thread_active ? LoadGpair(node_histogram + scan_begin + threadIdx.x)
                                : GradientPairInt64();
      GradientPairInt64 bin = parent_sum - rest - missing;
      // Whether the gradient of missing values is put to the left side.
      bool missing_left = true;
      float gain = thread_active ? LossChangeMissing(bin, missing, parent_sum, param, nidx, fidx,
                                                     evaluator, missing_left, rounding)
                                 : kNullGain;

      // Find thread with best gain
      auto best = MaxReduceT(temp_storage->max_reduce).Reduce({threadIdx.x, gain}, cub::ArgMax());
      // This reduce result is only valid in thread 0
      // broadcast to the rest of the warp
      auto best_thread = __shfl_sync(dh::WarpFullMask(), best.key, 0);
      // Best thread updates the split
      if (threadIdx.x == best_thread) {
        auto split_gidx = scan_begin + threadIdx.x;
        float fvalue = feature_values[split_gidx];
        GradientPairInt64 left = missing_left ? bin + missing : bin;
        GradientPairInt64 right = parent_sum - left;
        best_split->UpdateCat(gain, missing_left ? kLeftDir : kRightDir,
                              static_cast<bst_cat_t>(fvalue), fidx, left, right);
      }

      __syncwarp();
    }
  }
  /**
   * \brief Gather and update the best split.
   */
  __device__ __forceinline__ void PartitionUpdate(bst_bin_t scan_begin, bool thread_active,
                                                  bool missing_left, bst_bin_t it,
                                                  GradientPairInt64 const &left_sum,
                                                  GradientPairInt64 const &right_sum,
                                                  DeviceSplitCandidate *best_split) {
    auto gain = thread_active
                    ? evaluator.CalcSplitGain(param, nidx, fidx, rounding.ToFloatingPoint(left_sum),
                                              rounding.ToFloatingPoint(right_sum))
                    : kNullGain;

    // Find thread with best gain
    auto best = MaxReduceT(temp_storage->max_reduce).Reduce({threadIdx.x, gain}, cub::ArgMax());
    // This reduce result is only valid in thread 0
    // broadcast to the rest of the warp
    auto best_thread = __shfl_sync(0xffffffff, best.key, 0);
    // Best thread updates the split
    if (threadIdx.x == best_thread) {
      assert(thread_active);
      // index of best threshold inside a feature.
      auto best_thresh = it - gidx_begin;
      best_split->UpdateCat(gain, missing_left ? kLeftDir : kRightDir, best_thresh, fidx, left_sum,
                            right_sum);
    }

    __syncwarp();
  }
  /**
   * \brief Partition-based split for categorical feature.
   */
  __device__ __forceinline__ void Partition(DeviceSplitCandidate *best_split,
                                            common::Span<bst_bin_t const> sorted_idx,
                                            EvalParam const &param) {
    bst_bin_t n_bins_feature = gidx_end - gidx_begin;
    auto n_bins = std::min(param.max_cat_threshold, n_bins_feature);

    bst_bin_t it_begin = gidx_begin;
    bst_bin_t it_end = it_begin + n_bins - 1;

    // forward
    for (bst_bin_t scan_begin = it_begin; scan_begin < it_end; scan_begin += kBlockSize) {
      auto it = scan_begin + static_cast<bst_bin_t>(threadIdx.x);
      bool thread_active = it < it_end;

      auto right_sum =
          thread_active ? LoadGpair(node_histogram + sorted_idx[it]) : GradientPairInt64();
      // No min value for cat feature, use inclusive scan.
      BlockScanT(temp_storage->scan).InclusiveSum(right_sum, right_sum, prefix_op);
      GradientPairInt64 left_sum = parent_sum - right_sum;

      PartitionUpdate(scan_begin, thread_active, true, it, left_sum, right_sum, best_split);
    }

    // backward
    it_begin = gidx_end - 1;
    it_end = it_begin - n_bins + 1;
    prefix_op = SumCallbackOp<GradientPairInt64>{};  // reset

    for (bst_bin_t scan_begin = it_begin; scan_begin > it_end; scan_begin -= kBlockSize) {
      auto it = scan_begin - static_cast<bst_bin_t>(threadIdx.x);
      bool thread_active = it > it_end;

      auto left_sum =
          thread_active ? LoadGpair(node_histogram + sorted_idx[it]) : GradientPairInt64();
      // No min value for cat feature, use inclusive scan.
      BlockScanT(temp_storage->scan).InclusiveSum(left_sum, left_sum, prefix_op);
      GradientPairInt64 right_sum = parent_sum - left_sum;

      PartitionUpdate(scan_begin, thread_active, false, it, left_sum, right_sum, best_split);
    }
  }
};

template <int kBlockThreads>
__global__ __launch_bounds__(kBlockThreads) void EvaluateSplitsKernel(
    bst_feature_t max_active_features, common::Span<const EvaluateSplitInputs> d_inputs,
    const EvaluateSplitSharedInputs shared_inputs, common::Span<bst_bin_t const> sorted_idx,
    const TreeEvaluator::SplitEvaluator<EvalParam> evaluator,
    common::Span<DeviceSplitCandidate> out_candidates) {
  // Aligned && shared storage for best_split
  __shared__ cub::Uninitialized<DeviceSplitCandidate> uninitialized_split;
  DeviceSplitCandidate &best_split = uninitialized_split.Alias();

  if (threadIdx.x == 0) {
    best_split = DeviceSplitCandidate{};
  }

  __syncthreads();

  // Allocate blocks to one feature of one node
  const auto input_idx = blockIdx.x / max_active_features;
  const EvaluateSplitInputs &inputs = d_inputs[input_idx];
  // One block for each feature. Features are sampled, so fidx != blockIdx.x
  // Some blocks may not have any feature to work on, they record an empty candidate.
  auto feature_offset =
      static_cast<decltype(inputs.feature_set.size())>(blockIdx.x % max_active_features);
  if (feature_offset >= inputs.feature_set.size()) {
    if (threadIdx.x == 0) {
      out_candidates[blockIdx.x] = best_split;
    }
    return;
  }
  int fidx = inputs.feature_set[feature_offset];

  using AgentT = EvaluateSplitAgent<kBlockThreads>;
  __shared__ typename AgentT::TempStorage temp_storage;
  AgentT agent(&temp_storage, fidx, inputs, shared_inputs, evaluator);

  if (common::IsCat(shared_inputs.feature_types, fidx)) {
    auto n_bins_in_feat =
        shared_inputs.feature_segments[fidx + 1] - shared_inputs.feature_segments[fidx];
    if (common::UseOneHot(n_bins_in_feat, shared_inputs.param.max_cat_to_onehot)) {
      agent.OneHot(&best_split);
    } else {
      auto total_bins = shared_inputs.n_total_bins_per_target;
      auto offset = total_bins * static_cast<bst_idx_t>(input_idx);
      auto node_sorted_idx = sorted_idx.subspan(offset, total_bins);
      agent.Partition(&best_split, node_sorted_idx, shared_inputs.param);
    }
  } else {
    agent.Numerical(&best_split);
  }

  __syncthreads();
  if (threadIdx.x == 0) {
    // Record best loss for each feature
    out_candidates[blockIdx.x] = best_split;
  }
}

__device__ DeviceSplitCandidate operator+(const DeviceSplitCandidate &a,
                                          const DeviceSplitCandidate &b) {
  return b.loss_chg > a.loss_chg ? b : a;
}

/**
 * \brief Set the bits for categorical splits based on the split threshold.
 */
__device__ void SetCategoricalSplit(const EvaluateSplitSharedInputs &shared_inputs,
                                    common::Span<bst_bin_t const> d_sorted_idx, bst_feature_t fidx,
                                    std::size_t input_idx,
                                    common::Span<common::CatBitField::value_type> out,
                                    DeviceSplitCandidate const &out_split) {
  auto out_cats = common::CatBitField{out};

  // Simple case for one hot split
  if (common::UseOneHot(shared_inputs.FeatureBins(fidx), shared_inputs.param.max_cat_to_onehot)) {
    out_cats.Set(common::AsCat(out_split.thresh));
    return;
  }

  // partition-based split
  auto node_sorted_idx = d_sorted_idx.subspan(shared_inputs.n_total_bins_per_target * input_idx,
                                              shared_inputs.n_total_bins_per_target);
  auto const best_thresh = out_split.thresh;
  if (best_thresh == -1) {
    return;
  }
  auto f_sorted_idx = node_sorted_idx.subspan(shared_inputs.feature_segments[fidx],
                                              shared_inputs.FeatureBins(fidx));
  bool forward = out_split.dir == kLeftDir;
  bst_bin_t partition = forward ? best_thresh + 1 : best_thresh;
  auto beg = dh::tcbegin(f_sorted_idx);
  assert(partition > 0 && "Invalid partition.");
  thrust::for_each(thrust::seq, beg, beg + partition, [&](bst_bin_t bin) {
    auto cat = shared_inputs.feature_values[bin];
    out_cats.Set(common::AsCat(cat));
  });
}

namespace {
void LaunchEvaluateSplits(Context const *ctx, common::Span<EvaluateSplitInputs const> d_inputs,
                          EvaluateSplitSharedInputs const &shared_inputs,
                          common::Span<bst_bin_t const> d_sorted_idx,
                          TreeEvaluator::SplitEvaluator<EvalParam> evaluator,
                          common::Span<DeviceSplitCandidate> out_splits) {
  auto max_active_features = shared_inputs.max_active_feature;
  size_t combined_num_features = static_cast<std::size_t>(max_active_features) * d_inputs.size();
  CHECK_LE(combined_num_features, std::numeric_limits<std::uint32_t>::max());
  // Every block writes its candidate, no initialization is needed.
  dh::TemporaryArray<DeviceSplitCandidate> feature_best_splits(combined_num_features);

  // One block for each feature
  std::uint32_t constexpr kBlockThreads = dh::WarpThreads();
  dh::LaunchKernel{static_cast<uint32_t>(combined_num_features), kBlockThreads, 0,  // NOLINT
                   ctx->CUDACtx()->Stream()}(
      EvaluateSplitsKernel<kBlockThreads>, max_active_features, d_inputs, shared_inputs,
      d_sorted_idx, evaluator, dh::ToSpan(feature_best_splits));

  // Reduce to get best candidate for left and right child over all features
  auto reduce_offset = dh::MakeTransformIterator<size_t>(
      dh::make_counting_iterator(0llu),
      [=] __device__(size_t idx) -> size_t { return idx * max_active_features; });
  size_t temp_storage_bytes = 0;
  auto num_segments = out_splits.size();
  dh::safe_cuda(cub::DeviceSegmentedReduce::Sum(
      nullptr, temp_storage_bytes, feature_best_splits.data(), out_splits.data(), num_segments,
      reduce_offset, reduce_offset + 1, ctx->CUDACtx()->Stream()));
  dh::TemporaryArray<int8_t> temp(temp_storage_bytes);
  dh::safe_cuda(cub::DeviceSegmentedReduce::Sum(
      temp.data().get(), temp_storage_bytes, feature_best_splits.data(), out_splits.data(),
      num_segments, reduce_offset, reduce_offset + 1, ctx->CUDACtx()->Stream()));
}
}  // anonymous namespace

GPUExpandEntry GPUHistEvaluator::EvaluateSingleSplit(
    Context const *ctx, EvaluateSplitInputs const &input,
    EvaluateSplitSharedInputs const &shared_inputs) {
  dh::CachingDeviceUVector<EvaluateSplitInputs> inputs(1);
  dh::safe_cuda(cudaMemcpyAsync(inputs.data(), &input, sizeof(input), cudaMemcpyDefault,
                                ctx->CUDACtx()->Stream()));
  dh::CachingDeviceUVector<GPUExpandEntry> outputs(1);
  this->EvaluateSplits(ctx, dh::ToSpan(inputs), shared_inputs, input.nidx, dh::ToSpan(outputs));
  GPUExpandEntry entry;
  dh::safe_cuda(cudaMemcpyAsync(&entry, outputs.data(), sizeof(entry), cudaMemcpyDefault,
                                ctx->CUDACtx()->Stream()));
  ctx->CUDACtx()->Stream().Sync();
  return entry;
}

void GPUHistEvaluator::EvaluateSplits(Context const *ctx,
                                      common::Span<EvaluateSplitInputs const> d_inputs,
                                      EvaluateSplitSharedInputs const &shared_inputs,
                                      bst_node_t max_nidx,
                                      common::Span<GPUExpandEntry> out_splits) {
  xgboost_NVTX_FN_RANGE();
  auto n_targets = shared_inputs.Targets();
  auto evaluator = this->GetEvaluator();
  CHECK_EQ(n_targets, evaluator.n_targets);
  CHECK_EQ(n_targets, 1);
  auto n_features = shared_inputs.max_active_feature;
  CHECK_LT(n_features, shared_inputs.feature_segments.size());

  std::uint32_t n_nodes = d_inputs.size();
  CHECK_EQ(n_nodes, out_splits.size());
  if (n_nodes == 0) {
    return;
  }

  // Allocate weight and split sum storage on demand for the maximum node ID being evaluated.
  this->node_cat_storage_size_ = shared_inputs.cat_storage_size;
  Grow(&this->node_weights_, max_nidx, n_targets * NodeWeightBuffer::kWeightsPerNode);
  Grow(&this->split_sums_, max_nidx, n_targets);
  Grow(&this->split_cats_, max_nidx, this->node_cat_storage_size_);

  auto d_sorted_idx = this->SortHistogram(ctx, d_inputs, shared_inputs);

  dh::TemporaryArray<DeviceSplitCandidate> splits_out_storage(d_inputs.size());
  auto out = dh::ToSpan(splits_out_storage);
  if (n_features != 0) {
    LaunchEvaluateSplits(ctx, d_inputs, shared_inputs, d_sorted_idx, evaluator, out);
  }

  auto d_weights = this->GetNodeWeights();
  auto d_split_sums = dh::ToSpan(this->split_sums_);
  auto d_split_cats = dh::ToSpan(this->split_cats_);
  dh::LaunchN(d_inputs.size(), ctx->CUDACtx()->Stream(), [=] __device__(std::size_t i) {
    auto const &input = d_inputs[i];
    auto nidx = input.nidx;
    auto const &rounding = shared_inputs.roundings[0];
    auto parent = rounding.ToFloatingPoint(input.parent_sum[0]);
    d_weights.Base(nidx)[0] = evaluator.CalcWeight(nidx, shared_inputs.param, parent);

    auto split = n_features == 0 ? DeviceSplitCandidate{} : out[i];
    float parent_gain = evaluator.CalcGain(nidx, shared_inputs.param, parent);
    split.loss_chg = ThresholdLossChange(split.loss_chg - parent_gain, parent_gain);
    auto &entry = out_splits[i];
    entry = GPUExpandEntry{nidx, input.depth, split, parent.GetHess(), 0.0};

    auto cat_storage_size = shared_inputs.cat_storage_size;
    auto node_cats = d_split_cats.subspan(nidx * cat_storage_size, cat_storage_size);
    thrust::fill_n(thrust::seq, node_cats.data(), node_cats.size(), CatWordT{0});
    if (split.findex < 0) {
      return;
    }
    if (split.is_cat) {
      SetCategoricalSplit(shared_inputs, d_sorted_idx, split.findex, i, node_cats, split);
    }

    d_split_sums[nidx] = split.dir == kRightDir ? split.left_sum : split.right_sum;
    auto left = rounding.ToFloatingPoint(split.left_sum);
    auto right = rounding.ToFloatingPoint(split.right_sum);
    d_weights.Left(nidx)[0] = evaluator.CalcWeight(nidx, shared_inputs.param, left);
    d_weights.Right(nidx)[0] = evaluator.CalcWeight(nidx, shared_inputs.param, right);
    entry.left_hess = left.GetHess();
    entry.right_hess = right.GetHess();
  });
}

void GPUHistEvaluator::CopyToHost(Context const *ctx, bst_node_t first_nidx, bst_node_t last_nidx) {
  CHECK_LE(first_nidx, last_nidx);
  auto copy = [&](auto const &d_vec, auto *h_vec, std::size_t n_per_node) {
    if (n_per_node == 0) {
      return;
    }
    auto required = static_cast<std::size_t>(last_nidx + 1) * n_per_node;
    CHECK_GE(d_vec.size(), required);
    if (h_vec->size() < required) {
      h_vec->resize(required);
    }
    auto offset = static_cast<std::size_t>(first_nidx) * n_per_node;
    auto n_bytes = (required - offset) * sizeof(*h_vec->data());
    dh::safe_cuda(cudaMemcpyAsync(h_vec->data() + offset, d_vec.data() + offset, n_bytes,
                                  cudaMemcpyDeviceToHost, ctx->CUDACtx()->Stream()));
  };
  copy(this->node_weights_, &this->h_node_weights_,
       this->Targets() * NodeWeightBuffer::kWeightsPerNode);
  copy(this->split_cats_, &this->h_split_cats_, this->node_cat_storage_size_);
}

void GPUHistEvaluator::ApplyTreeSplit(Context const *ctx, RegTree const *p_tree,
                                      common::Span<GPUExpandEntry const> h_candidates) {
  xgboost_NVTX_FN_RANGE();
  CHECK(!h_candidates.empty());
  auto h_splits = this->h_splits_.GetSpan<NodeSplit>(h_candidates.size());
  bst_node_t max_nidx{0};
  for (std::size_t i = 0; i < h_candidates.size(); ++i) {
    auto const &c = h_candidates[i];
    h_splits[i] = {c.nidx, p_tree->LeftChild(c.nidx), p_tree->RightChild(c.nidx),
                   static_cast<bst_feature_t>(c.split.findex), c.split.dir};
    max_nidx = std::max({max_nidx, h_splits[i].left_nidx, h_splits[i].right_nidx});
  }
  this->d_splits_.resize(h_splits.size());
  dh::safe_cuda(cudaMemcpyAsync(this->d_splits_.data(), h_splits.data(), h_splits.size_bytes(),
                                cudaMemcpyDefault, ctx->CUDACtx()->Stream()));
  auto d_splits = dh::ToSpan(this->d_splits_);

  auto weights = this->GetNodeWeights();
  this->tree_evaluator_->AddSplits(d_splits.size(), max_nidx,
                                   [=] XGBOOST_DEVICE(std::size_t i, bst_target_t t) {
                                     auto const &s = d_splits[i];
                                     return TreeEvaluator::SplitBounds{s.nidx,
                                                                       s.left_nidx,
                                                                       s.right_nidx,
                                                                       s.fidx,
                                                                       weights.Left(s.nidx)[t],
                                                                       weights.Right(s.nidx)[t]};
                                   });

  // Assign the node sums for the next evaluation.
  this->AllocNodeSum(max_nidx);
  auto node_sums = dh::ToSpan(this->node_sums_);
  auto split_sums = dh::ToSpan(this->split_sums_);
  auto n_targets = this->Targets();
  dh::LaunchN(n_targets * d_splits.size(), ctx->CUDACtx()->Stream(),
              [=] XGBOOST_DEVICE(std::size_t i) {
                auto const &s = d_splits[i / n_targets];
                auto t = i % n_targets;
                auto parent = node_sums[s.nidx * n_targets + t];
                auto child = split_sums[s.nidx * n_targets + t];
                auto non_missing = s.dir == kRightDir ? s.left_nidx : s.right_nidx;
                auto missing = s.dir == kRightDir ? s.right_nidx : s.left_nidx;
                node_sums[non_missing * n_targets + t] = child;
                node_sums[missing * n_targets + t] = parent - child;
              });
}
}  // namespace xgboost::tree
