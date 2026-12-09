/**
 * Copyright 2020-2026, XGBoost Contributors
 */
#include <thrust/execution_policy.h>  // for seq
#include <thrust/fill.h>              // for fill_n

#include <algorithm>                   // for max, min
#include <cstdint>                     // for int32_t
#include <cub/block/block_reduce.cuh>  // for BlockReduce
#include <cub/util_type.cuh>           // for KeyValuePair
#include <cub/warp/warp_reduce.cuh>    // for WarpReduce
#include <cub/warp/warp_scan.cuh>      // for WarpScan
#include <cuda/ptx>                    // for get_sreg_laneid
#include <cuda/std/cmath>              // for isfinite
#include <cuda/std/functional>         // for plus
#include <limits>                      // for numeric_limits

#include "../../common/categorical.h"     // for CatBitField, UseOneHot
#include "../../common/cuda_context.cuh"  // for CUDAContext
#include "../../common/nvtx_utils.h"      // for xgboost_NVTX_FN_RANGE
#include "../hist/scan_bins.h"            // for ReverseBin, PartitionScanSize, PartitionRightSize
#include "../split_gain.h"                // for ThresholdLossChange
#include "evaluate_splits.cuh"
#include "histogram.cuh"         // for LoadGpair
#include "xgboost/tree_model.h"  // for RegTree

namespace xgboost::tree {
namespace {
using ScanT = cub::WarpScan<GradientPairInt64>;
using ArgMaxT = cub::KeyValuePair<std::int32_t, float>;
using MaxT = cub::WarpReduce<ArgMaxT>;
using SumT = cub::WarpReduce<GradientPairInt64>;

XGBOOST_DEV_INLINE bool IsBackward(SplitKind kind, DefaultDirection dir) {
  return (kind == SplitKind::kPartition && dir == kRightDir) ||
         (kind == SplitKind::kNumerical && dir == kLeftDir);
}

// Sum one target's histogram bins in [begin, end). Lane 0 receives the total.
XGBOOST_DEV_INLINE GradientPairInt64 SumBins(GradientPairInt64 const *hist, bst_bin_t begin,
                                             bst_bin_t end, SumT::TempStorage *storage,
                                             bst_bin_t const *sorted_idx = nullptr) {
  GradientPairInt64 local;
  auto lane_idx = cuda::ptx::get_sreg_laneid();
  for (std::int64_t i = static_cast<std::int64_t>(begin) + lane_idx; i < end;
       i += dh::WarpThreads()) {
    local += LoadGpair(hist + (sorted_idx ? sorted_idx[i] : i));
  }
  return SumT{*storage}.Sum(local);
}

/**
 * @brief Find the best split of one feature for one node, using a warp.
 *
 * Each pass uses one gradient sum per target. The finalizer restores the child sums
 * from the histogram of the winning feature.
 */
template <std::size_t kTargets>
struct EvaluateSplitAgent {
  struct TempStorage {
    ScanT::TempStorage scan;
    MaxT::TempStorage max;
    SumT::TempStorage sum;
  };

  EvaluateSplitInputs const &node;
  EvaluateSplitSharedInputs const &shared;
  TreeEvaluator::SplitEvaluator<EvalParam> const &evaluator;
  bst_feature_t fidx;
  bst_bin_t begin;
  bst_bin_t end;
  bst_bin_t const *sorted_idx;
  // Per-target scan prefixes, or observed totals for one-hot splits.
  common::Span<GradientPairInt64> feature_sums;
  TempStorage *storage;
  DeviceSplitCandidate *best;
  double parent_gain{0};

  [[nodiscard]] __device__ bst_target_t Targets() const {
    if constexpr (kTargets == common::dynamic_extent) {
      return shared.Targets();
    } else {
      return kTargets;
    }
  }

  __device__ EvaluateSplitAgent(EvaluateSplitInputs const &node,
                                EvaluateSplitSharedInputs const &shared,
                                TreeEvaluator::SplitEvaluator<EvalParam> const &evaluator,
                                bst_feature_t fidx, bst_bin_t const *sorted_idx,
                                common::Span<GradientPairInt64> feature_sums, TempStorage *storage,
                                DeviceSplitCandidate *best)
      : node{node},
        shared{shared},
        evaluator{evaluator},
        fidx{fidx},
        begin{static_cast<bst_bin_t>(shared.feature_segments[fidx])},
        end{static_cast<bst_bin_t>(shared.feature_segments[fidx + 1])},
        sorted_idx{sorted_idx},
        feature_sums{feature_sums},
        storage{storage},
        best{best} {
    common::Span<GradientQuantiser const, kTargets> roundings{shared.roundings.data(),
                                                              this->Targets()};
    QuantizedGradientSum<kTargets> parent{node.parent_sum.data(), roundings};
    parent_gain = evaluator.CalcGain(node.nidx, shared.param, parent);
  }

  template <SplitKind kKind, DefaultDirection kDir>
  [[nodiscard]] __device__ bst_bin_t OrderedBin(bst_bin_t bin) const {
    if (IsBackward(kKind, kDir)) {
      return RevBinIdx(begin, end, bin);
    }
    return bin;
  }
  [[nodiscard]] __device__ GradientPairInt64 const *Histogram(bst_target_t t) const {
    return node.histogram.data() + static_cast<std::size_t>(t) * shared.n_total_bins_per_target;
  }

  // Sum the observed categories once for the one-hot passes.
  __device__ void SumCategories() {
    auto lane_idx = cuda::ptx::get_sreg_laneid();
    for (bst_target_t t = 0; t < this->Targets(); ++t) {
      auto total = SumBins(this->Histogram(t), begin, end, &storage->sum);
      if (lane_idx == 0) {
        feature_sums[t] = total;
      }
      __syncwarp();
    }
  }

  // After summing the observed bins, compare each target with its node total.
  [[nodiscard]] __device__ bool HasMissing() const {
    for (bst_target_t t = 0, n_targets = this->Targets(); t < n_targets; ++t) {
      if (!(feature_sums[t] == node.parent_sum[t])) {
        return true;
      }
    }
    return false;
  }

  // Lane 0 seeds the scan with the preceding tiles' sum and saves the updated sum.
  [[nodiscard]] __device__ GradientPairInt64 ScanTile(GradientPairInt64 bin, bst_target_t t,
                                                      bst_bin_t lane_idx) {
    if (lane_idx == 0) {
      bin += feature_sums[t];
    }
    GradientPairInt64 aggregate;
    ScanT(storage->scan).InclusiveScan(bin, bin, cuda::std::plus{}, aggregate);
    __syncwarp();
    if (lane_idx == 0) {
      feature_sums[t] = aggregate;
    }
    return bin;
  }

  /**
   * @brief Enumerate split points for a feature.
   *
   * @tparam kDir The default direction for missing values. One-hot starts with kLeftDir
   *              and evaluates both directions if there are missing values.
   */
  template <SplitKind kKind, DefaultDirection kDir>
  __device__ void Enumerate() {
    auto const lane_idx = static_cast<bst_bin_t>(cuda::ptx::get_sreg_laneid());
    auto n_targets = this->Targets();
    auto limit = this->end;
    if constexpr (kKind == SplitKind::kPartition) {
      limit = begin + PartitionScanSize(end - begin, shared.param.max_cat_threshold);
    }
    if constexpr (kKind != SplitKind::kOneHot) {
      for (bst_target_t t = lane_idx; t < n_targets; t += dh::WarpThreads()) {
        feature_sums[t] = GradientPairInt64{};
      }
      __syncwarp();
    }
    // A tile has the same size of a CUDA warp.
    for (std::int64_t tile = begin; tile < limit; tile += dh::WarpThreads()) {
      auto bin_idx = tile + lane_idx;
      auto pos = static_cast<bst_bin_t>(std::min<std::int64_t>(bin_idx, limit - 1));
      auto bin_offset = this->OrderedBin<kKind, kDir>(pos);
      if constexpr (kKind == SplitKind::kPartition) {
        bin_offset = sorted_idx[bin_offset];
      }
      double gain = 0, left_hess = 0, right_hess = 0;
      for (bst_target_t t = 0; t < n_targets; ++t) {
        auto bin =
            bin_idx < limit ? LoadGpair(this->Histogram(t) + bin_offset) : GradientPairInt64{};
        if constexpr (kKind != SplitKind::kOneHot) {
          bin = this->ScanTile(bin, t, lane_idx);
        } else if constexpr (kDir == kRightDir) {
          bin = feature_sums[t] - bin;
        }
        auto rounding = shared.roundings[t];
        auto child = rounding.ToFloatingPoint(bin);
        auto sibling = rounding.ToFloatingPoint(node.parent_sum[t] - bin);
        auto const &left = kDir == kRightDir ? child : sibling;
        auto const &right = kDir == kRightDir ? sibling : child;
        left_hess += left.GetHess();
        right_hess += right.GetHess();
        gain += evaluator.CalcTargetSplitGain(shared.param, node.nidx, fidx, t, n_targets == 1,
                                              left, right);
      }
      float loss_chg = -std::numeric_limits<float>::infinity();
      if (bin_idx < limit && IsValidSplit(shared.param, left_hess, right_hess, n_targets)) {
        // Subtract the parent gain in double before narrowing, as the CPU implementation does.
        auto candidate_gain = static_cast<float>(gain - parent_gain);
        // Discard overflow before ArgMax so it cannot hide a finite candidate in this tile.
        if (cuda::std::isfinite(candidate_gain)) {
          loss_chg = candidate_gain;
        }
      }

      auto max = MaxT(storage->max).Reduce({lane_idx, loss_chg}, cub::ArgMax{});
      // Lane 0 owns the candidate throughout both passes.
      if (lane_idx == 0 && tile + max.key < limit) {
        auto bin = static_cast<bst_bin_t>(tile + max.key);
        best->Update(max.value, this->OrderedBin<kKind, kDir>(bin), kDir, kKind);
      }
      __syncwarp();
    }
  }

  __device__ void OneHot() {
    bool has_missing = false;
    if (!shared.is_dense) {
      this->SumCategories();
      has_missing = this->HasMissing();
    }
    this->Enumerate<SplitKind::kOneHot, kLeftDir>();
    if (has_missing) {
      this->Enumerate<SplitKind::kOneHot, kRightDir>();
    }
  }
  __device__ void Partition() {
    this->Enumerate<SplitKind::kPartition, kLeftDir>();
    this->Enumerate<SplitKind::kPartition, kRightDir>();
  }
  __device__ void Numerical() {
    this->Enumerate<SplitKind::kNumerical, kRightDir>();
    // Without missing values, the backward pass enumerates the same splits.
    auto has_missing = !shared.is_dense && this->HasMissing();
    // Finish reading the observed sums before the backward pass resets the prefixes.
    __syncwarp();
    if (has_missing) {
      this->Enumerate<SplitKind::kNumerical, kLeftDir>();
    }
  }
};

// This kernel uses block_size == warp_size. Each thread has a large amount of work, and
// with a single warp, synchronisation is performed with warp intrinsics.
template <std::size_t kTargets>
__global__ __launch_bounds__(dh::WarpThreads()) void EvaluateSplitsKernel(
    common::Span<EvaluateSplitInputs const> nodes, EvaluateSplitSharedInputs shared,
    common::Span<bst_bin_t const> sorted_idx, TreeEvaluator::SplitEvaluator<EvalParam> evaluator,
    common::Span<GradientPairInt64> scan_sums, common::Span<DeviceSplitCandidate> out) {
  using Enumerator = EvaluateSplitAgent<kTargets>;
  __shared__ typename Enumerator::TempStorage storage;
  DeviceSplitCandidate best;

  auto const lane_idx = cuda::ptx::get_sreg_laneid();
  auto n_features = shared.max_active_feature;
  std::size_t nidx_in_set = blockIdx.x / n_features;
  auto const &node = nodes[nidx_in_set];
  decltype(sorted_idx) node_sorted_idx;
  if (!sorted_idx.empty()) {
    node_sorted_idx = sorted_idx.subspan(nidx_in_set * shared.n_total_bins_per_target,
                                         shared.n_total_bins_per_target);
  }
  // Features are sampled, some blocks may not have any feature to work on.
  auto fidx_in_set = blockIdx.x % n_features;
  if (fidx_in_set >= node.feature_set.size()) {
    if (lane_idx == 0) {
      out[blockIdx.x] = best;
    }
    return;
  }

  auto fidx = node.feature_set[fidx_in_set];
  auto n_targets = kTargets == common::dynamic_extent ? shared.Targets() : kTargets;
  auto feature_sums =
      scan_sums.subspan(static_cast<std::size_t>(blockIdx.x) * n_targets, n_targets);

  Enumerator enumerator{node,         shared,   evaluator, fidx, node_sorted_idx.data(),
                        feature_sums, &storage, &best};
  switch (shared.FeatSplitKind(fidx)) {
    case SplitKind::kPartition: {
      enumerator.Partition();
      break;
    }
    case SplitKind::kOneHot: {
      enumerator.OneHot();
      break;
    }
    case SplitKind::kNumerical: {
      enumerator.Numerical();
      break;
    }
  }
  if (lane_idx == 0) {
    best.loss_chg = ThresholdLossChange(best.loss_chg, enumerator.parent_gain, n_targets);
    out[blockIdx.x] = best;
  }
}

// Each warp restores the non-missing child's sum for one target at a time.
template <std::int32_t kBlockThreads>
__device__ void RestoreBest(EvaluateSplitInputs const &input, bst_bin_t n_bins_per_targets,
                            DeviceSplitCandidate const &split, bst_bin_t begin, bst_bin_t end,
                            bst_bin_t const *sorted_idx, common::Span<GradientPairInt64> sums) {
  constexpr auto kWarps = kBlockThreads / dh::WarpThreads();
  __shared__ SumT::TempStorage storage[kWarps];
  auto warp_idx = threadIdx.x / dh::WarpThreads();
  auto lane_idx = cuda::ptx::get_sreg_laneid();
  // SumBins uses a half-open range [begin, end). Suppose the feature has bins 10 through
  // 14 and split.bin == 12:
  // - Backward scan: The scan accumulated 14, 13, 12. Setting begin = split.bin gives [12, 15)
  // - Forward scan: The scan accumulated 10, 11, 12. Setting end = split.bin + 1 gives [10, 13)
  if (split.kind == SplitKind::kOneHot) {
    if (split.dir == kLeftDir) {
      begin = split.bin;
      end = split.bin + 1;
    }
  } else if (IsBackward(split.kind, split.dir)) {
    begin = split.bin;
  } else {
    end = split.bin + 1;
  }

  for (std::size_t t = warp_idx; t < sums.size(); t += kWarps) {
    auto hist = input.histogram.data() + t * n_bins_per_targets;
    auto sum = SumBins(hist, begin, end, &storage[warp_idx], sorted_idx);
    if (lane_idx == 0) {
      if (split.kind == SplitKind::kOneHot && split.dir == kRightDir) {
        // The left child receives every observed category except the selected one.
        sum -= LoadGpair(hist + split.bin);
      }
      sums[t] = sum;
    }
    __syncwarp();
  }
}

// Encode the numerical threshold or the categories routed to the right child.
__device__ void SetSplitValue(EvaluateSplitSharedInputs const &shared,
                              common::Span<bst_bin_t const> node_sorted_idx,
                              common::Span<CatWordT> d_split_cats, GPUExpandEntry *entry) {
  auto const &split = entry->split;
  auto begin = static_cast<bst_bin_t>(shared.feature_segments[entry->findex]);
  if (!split.IsCategorical()) {
    // The backward scan places the split before the winning bin.
    auto cut = split.dir == kLeftDir ? split.bin - 1 : split.bin;
    entry->fvalue =
        cut < begin ? -std::numeric_limits<float>::infinity() : shared.feature_values[cut];
    return;
  }

  entry->fvalue = std::numeric_limits<float>::quiet_NaN();
  auto size = shared.cat_storage_size;
  auto node_cats = d_split_cats.subspan(entry->nidx * size, size);
  thrust::fill_n(thrust::seq, node_cats.data(), node_cats.size(), CatWordT{0});
  common::CatBitField cats{node_cats};
  if (split.kind == SplitKind::kOneHot) {
    cats.Set(common::AsCat(shared.feature_values[split.bin]));
    return;
  }

  auto n_right = PartitionRightSize(split.bin - begin, split.dir == kLeftDir);
  for (auto bin : node_sorted_idx.subspan(begin, n_right)) {
    cats.Set(common::AsCat(shared.feature_values[bin]));
  }
}

// Return the winning index within the sampled feature set to every thread in the block.
template <std::int32_t kBlockThreads>
__device__ bst_feature_t BestSplitIndex(common::Span<DeviceSplitCandidate const> splits) {
  using Key = cub::KeyValuePair<bst_feature_t, float>;
  using Reduce = cub::BlockReduce<Key, kBlockThreads>;
  __shared__ typename Reduce::TempStorage storage;
  __shared__ bst_feature_t best_fidx;

  // ArgMax breaks gain ties by position. Sampled features are sorted, so the lower ID wins ties.
  Key best{static_cast<bst_feature_t>(splits.size()), -std::numeric_limits<float>::infinity()};
  for (std::size_t i = threadIdx.x; i < splits.size(); i += kBlockThreads) {
    best = cub::ArgMax{}(best, Key{static_cast<bst_feature_t>(i), splits[i].loss_chg});
  }
  best = Reduce{storage}.Reduce(best, cub::ArgMax{});
  // Broadcast the best through the shared memory.
  if (threadIdx.x == 0) {
    best_fidx = best.key;
  }
  __syncthreads();
  return best_fidx;
}

// Each thread computes weights for its targets; thread zero receives the child Hessian totals.
template <std::int32_t kBlockThreads>
__device__ void SetNodeWeights(EvaluateSplitInputs const &input,
                               EvaluateSplitSharedInputs const &shared,
                               TreeEvaluator::SplitEvaluator<EvalParam> evaluator,
                               common::Span<GradientPairInt64 const> child_sum,
                               GPUHistEvaluator::NodeWeightBuffer weights, GPUExpandEntry *entry) {
  auto nidx = input.nidx;
  auto base_weight = weights.Base(nidx);
  auto left_weight = weights.Left(nidx);
  auto right_weight = weights.Right(nidx);
  double2 hess{0.0, 0.0};
  auto targets = shared.Targets();
  for (bst_target_t t = threadIdx.x; t < targets; t += kBlockThreads) {
    auto const &rounding = shared.roundings[t];
    auto parent = rounding.ToFloatingPoint(input.parent_sum[t]);
    base_weight[t] = evaluator.CalcWeight(nidx, t, shared.param, parent);
    if (child_sum.empty()) {
      // A node without a split keeps its total Hessian in left_hess.
      hess.x += parent.GetHess();
      continue;
    }
    auto sum = child_sum[t];
    auto child = rounding.ToFloatingPoint(sum);
    auto sibling = rounding.ToFloatingPoint(input.parent_sum[t] - sum);
    auto const &left = entry->split.dir == kRightDir ? child : sibling;
    auto const &right = entry->split.dir == kRightDir ? sibling : child;
    auto [lw, rw] = evaluator.CalcSplitWeights(shared.param, nidx, entry->findex, t, left, right);
    left_weight[t] = lw;
    right_weight[t] = rw;
    hess.x += left.GetHess();
    hess.y += right.GetHess();
  }
  if (targets > 1) {
    using Reduce = cub::BlockReduce<double2, kBlockThreads>;
    __shared__ typename Reduce::TempStorage storage;
    hess = Reduce{storage}.Reduce(
        hess, [] __device__(double2 a, double2 b) { return double2{a.x + b.x, a.y + b.y}; });
  }
  if (threadIdx.x == 0) {
    entry->left_hess = hess.x;
    entry->right_hess = hess.y;
  }
}

// One block for each node. Wide datasets have many candidates per node, a single warp
// cannot saturate the memory bandwidth.
template <std::int32_t kBlockThreads>
__global__ __launch_bounds__(kBlockThreads) void FinalizeSplitsKernel(
    common::Span<EvaluateSplitInputs const> d_inputs, EvaluateSplitSharedInputs shared,
    common::Span<bst_bin_t const> d_sorted_idx, TreeEvaluator::SplitEvaluator<EvalParam> evaluator,
    common::Span<DeviceSplitCandidate const> d_splits, GPUHistEvaluator::NodeWeightBuffer d_weights,
    common::Span<GradientPairInt64> d_split_sums, common::Span<CatWordT> d_split_cats,
    common::Span<GPUExpandEntry> out_splits) {
  std::size_t nidx_in_set = blockIdx.x;
  auto const &input = d_inputs[nidx_in_set];
  auto n_features = shared.max_active_feature;
  auto node_splits = d_splits.subspan(nidx_in_set * n_features, n_features);
  auto best = BestSplitIndex<kBlockThreads>(node_splits);
  GPUExpandEntry entry{input.nidx, input.depth};
  common::Span<GradientPairInt64> split_sum;
  if (best < node_splits.size() && node_splits[best].bin >= 0) {
    auto const split = node_splits[best];
    auto fidx = input.feature_set[best];
    auto begin = static_cast<bst_bin_t>(shared.feature_segments[fidx]);
    auto n_targets = shared.Targets();
    split_sum = d_split_sums.subspan(static_cast<std::size_t>(input.nidx) * n_targets, n_targets);
    common::Span<bst_bin_t const> node_sorted_idx;
    if (split.kind == SplitKind::kPartition) {
      auto n_bins = shared.n_total_bins_per_target;
      node_sorted_idx = d_sorted_idx.subspan(nidx_in_set * n_bins, n_bins);
    }
    RestoreBest<kBlockThreads>(input, shared.n_total_bins_per_target, split, begin,
                               shared.feature_segments[fidx + 1], node_sorted_idx.data(),
                               split_sum);
    __syncthreads();
    entry.split = split;
    entry.findex = fidx;
    if (threadIdx.x == 0) {
      SetSplitValue(shared, node_sorted_idx, d_split_cats, &entry);
    }
  }
  SetNodeWeights<kBlockThreads>(input, shared, evaluator, split_sum, d_weights, &entry);
  if (threadIdx.x == 0) {
    out_splits[nidx_in_set] = entry;
  }
}
}  // anonymous namespace

void GPUHistEvaluator::EvaluateSplits(Context const *ctx, common::Span<EvaluateSplitInputs> inputs,
                                      EvaluateSplitSharedInputs shared_inputs,
                                      common::Span<GPUExpandEntry> out, bool copy_weights) {
  xgboost_NVTX_FN_RANGE();
  auto n_targets = shared_inputs.Targets();
  auto evaluator = this->GetEvaluator();
  CHECK_EQ(n_targets, evaluator.n_targets);
  std::uint32_t n_nodes = inputs.size();
  CHECK_EQ(n_nodes, out.size());
  if (n_nodes == 0) {
    return;
  }
  dh::CachingDeviceUVector<EvaluateSplitInputs> input_storage(n_nodes);
  auto d_inputs = dh::ToSpan(input_storage);
  auto n_features = interaction_constraints_.Query(ctx, inputs, d_inputs);
  shared_inputs.max_active_feature = n_features;
  CHECK_LT(n_features, shared_inputs.feature_segments.size());
  dh::CachingDeviceUVector<GPUExpandEntry> out_splits(n_nodes);

  auto [first, last] = std::minmax_element(
      inputs.begin(), inputs.end(), [](auto const &l, auto const &r) { return l.nidx < r.nidx; });
  auto max_nidx = last->nidx;
  // Allocate weight and split sum storage on demand for the maximum node ID being evaluated.
  this->node_cat_storage_size_ = shared_inputs.cat_storage_size;
  Grow(&this->node_weights_, max_nidx, n_targets * NodeWeightBuffer::kWeightsPerNode);
  Grow(&this->split_sums_, max_nidx, n_targets);
  Grow(&this->split_cats_, max_nidx, this->node_cat_storage_size_);

  auto d_sorted_idx = this->SortHistogram(ctx, d_inputs, shared_inputs);

  // Find the best split for each feature. Empty workers in distributed training have no
  // feature and produce no valid split.
  std::size_t n_blocks = static_cast<std::size_t>(n_nodes) * n_features;
  dh::CachingDeviceUVector<DeviceSplitCandidate> d_splits(n_blocks);
  this->scan_sums_.clear();
  this->scan_sums_.resize(n_blocks * n_targets);
  auto kernel =
      n_targets == 1 ? EvaluateSplitsKernel<1> : EvaluateSplitsKernel<common::dynamic_extent>;
  CHECK_LE(n_blocks, std::numeric_limits<std::uint32_t>::max());
  dh::LaunchKernel{static_cast<std::uint32_t>(n_blocks), dh::WarpThreads(), 0,  // NOLINT
                   ctx->CUDACtx()->Stream()}(kernel, d_inputs, shared_inputs, d_sorted_idx,
                                             evaluator, dh::ToSpan(this->scan_sums_),
                                             dh::ToSpan(d_splits));

  // Find the best split for each node, then calculate and persist weights and categories.
  constexpr std::int32_t kFinalizeThreads = 256;
  dh::LaunchKernel{n_nodes, kFinalizeThreads, 0, ctx->CUDACtx()->Stream()}(  // NOLINT
      FinalizeSplitsKernel<kFinalizeThreads>, d_inputs, shared_inputs, d_sorted_idx, evaluator,
      dh::ToSpan(d_splits), this->GetNodeWeights(), dh::ToSpan(this->split_sums_),
      dh::ToSpan(this->split_cats_), dh::ToSpan(out_splits));

  auto stream = ctx->CUDACtx()->Stream();
  dh::safe_cuda(
      cudaMemcpyAsync(out.data(), out_splits.data(), out.size_bytes(), cudaMemcpyDefault, stream));
  if (copy_weights) {
    this->CopyToHost(ctx, first->nidx, max_nidx);
  }
  stream.Sync();
  if (!interaction_constraints_.Features()) {
    return;
  }
  for (std::size_t i = 0; i < out.size(); ++i) {
    if (out[i].GetLossChange() > 0.0f) {
      interaction_constraints_.Split(ctx, inputs[i].parent, out[i].nidx, out[i].findex);
    }
  }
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
                   static_cast<bst_feature_t>(c.findex), c.split.dir};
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

  // Assign the child node sums for the next evaluation.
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
