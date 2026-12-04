/**
 * Copyright 2020-2026, XGBoost Contributors
 */
#include <thrust/execution_policy.h>  // for seq
#include <thrust/fill.h>              // for fill_n

#include <algorithm>                   // for max, min
#include <cstdint>                     // for int32_t
#include <cub/block/block_reduce.cuh>  // for BlockReduce
#include <cub/util_type.cuh>           // for KeyValuePair, Uninitialized
#include <cub/warp/warp_reduce.cuh>    // for WarpReduce
#include <cub/warp/warp_scan.cuh>      // for WarpScan
#include <cuda/ptx>                    // for get_sreg_laneid
#include <cuda/std/cmath>              // for isfinite
#include <cuda/std/functional>         // for plus
#include <limits>                      // for numeric_limits
#include <type_traits>                 // for integral_constant

#include "../../common/categorical.h"     // for CatBitField, UseOneHot
#include "../../common/cuda_context.cuh"  // for CUDAContext
#include "../../common/nvtx_utils.h"      // for xgboost_NVTX_FN_RANGE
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

// Reversed bin index for the backward pass. All inputs are global across features.
XGBOOST_DEV_INLINE bst_bin_t RevBinIdx(bst_bin_t begin, bst_bin_t end, bst_bin_t bin) {
  return begin + (end - bin - 1);
}

/**
 * @brief Find the best split of one feature for one node, using a warp.
 *
 * A pass scans the histogram in one direction. Only the running prefix of each target is
 * retained during the scan. With multiple targets, the child sums of the best split are
 * restored for the winning feature during finalization.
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
  // Per-target prefix sum for scans, or sum of all categories for one-hot.
  common::Span<GradientPairInt64> carry;
  // The winning lane saves its child sum here for a single target.
  common::Span<GradientPairInt64> scratch;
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
                                common::Span<GradientPairInt64> carry,
                                common::Span<GradientPairInt64> scratch, TempStorage *storage,
                                DeviceSplitCandidate *best)
      : node{node},
        shared{shared},
        evaluator{evaluator},
        fidx{fidx},
        begin{static_cast<bst_bin_t>(shared.feature_segments[fidx])},
        end{static_cast<bst_bin_t>(shared.feature_segments[fidx + 1])},
        sorted_idx{sorted_idx},
        carry{carry},
        scratch{scratch},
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

  // carry[t] stores the sums for target t over rows in this node that have a non-missing
  // value for this feature.
  __device__ void SumCategories() {
    auto lane = static_cast<bst_bin_t>(cuda::ptx::get_sreg_laneid());
    for (bst_target_t t = 0; t < this->Targets(); ++t) {
      GradientPairInt64 local;
      for (auto i = begin + lane; i < end; i += dh::WarpThreads()) {
        local += LoadGpair(this->Histogram(t) + i);
      }
      auto total = SumT(storage->sum).Sum(local);
      if (lane == 0) {
        carry[t] = total;
      }
      __syncwarp();
    }
  }

  // Whether the sum of the observed bins in carry differs from the node sum.
  [[nodiscard]] __device__ bool HasMissing() const {
    for (bst_target_t t = 0, n_targets = this->Targets(); t < n_targets; ++t) {
      if (!(carry[t] == node.parent_sum[t])) {
        return true;
      }
    }
    return false;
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
      // A partition must leave at least one category on each side.
      limit = begin + std::min(shared.param.max_cat_threshold, this->end - begin) - 1;
    }
    if constexpr (kKind != SplitKind::kOneHot) {
      for (bst_target_t t = lane_idx; t < n_targets; t += dh::WarpThreads()) {
        carry[t] = GradientPairInt64{};
      }
      __syncwarp();
    }
    // A tile has the same size of a CUDA warp.
    for (bst_bin_t tile = begin; tile < limit; tile += dh::WarpThreads()) {
      auto bin_idx = tile + lane_idx;
      auto bin_offset = this->OrderedBin<kKind, kDir>(std::min(bin_idx, end - 1));
      if constexpr (kKind == SplitKind::kPartition) {
        bin_offset = sorted_idx[bin_offset];
      }
      double gain = 0, left_hess = 0, right_hess = 0;
      GradientPairInt64 bin;
      for (bst_target_t t = 0; t < n_targets; ++t) {
        bin = bin_idx < limit ? LoadGpair(this->Histogram(t) + bin_offset) : GradientPairInt64{};
        if constexpr (kKind == SplitKind::kOneHot) {
          if constexpr (kDir == kRightDir) {
            bin = carry[t] - bin;
          }
        } else {
          // The first lane provides the initial value for the scan
          if (lane_idx == 0) {
            bin += carry[t];
          }
          GradientPairInt64 aggregate;
          ScanT(storage->scan).InclusiveScan(bin, bin, cuda::std::plus{}, aggregate);
          __syncwarp();
          if (lane_idx == 0) {
            carry[t] = aggregate;
          }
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
      int updated_lane = -1;
      // Lane 0 owns the candidate throughout both passes.
      if (lane_idx == 0 &&
          best->Update(max.value, this->OrderedBin<kKind, kDir>(tile + max.key), kDir, kKind)) {
        updated_lane = max.key;
      }
      if constexpr (kTargets == 1) {
        // The winning lane already holds the complete child sum.
        if (lane_idx == __shfl_sync(dh::WarpFullMask(), updated_lane, 0)) {
          this->scratch[0] = bin;
        }
      }
      __syncwarp();
    }
  }

  template <SplitKind kKind>
  __device__ void Run() {
    if constexpr (kKind == SplitKind::kOneHot) {
      bool has_missing = false;
      if (!shared.is_dense) {
        this->SumCategories();
        has_missing = this->HasMissing();
      }
      this->Enumerate<kKind, kLeftDir>();
      if (has_missing) {
        this->Enumerate<kKind, kRightDir>();
      }
    } else if constexpr (kKind == SplitKind::kPartition) {
      this->Enumerate<kKind, kLeftDir>();
      this->Enumerate<kKind, kRightDir>();
    } else {
      this->Enumerate<kKind, kRightDir>();
      // Without missing values, the backward pass enumerates the same splits.
      auto has_missing = !shared.is_dense && this->HasMissing();
      // Finish reading the observed sums before the numerical backward pass clears carry.
      __syncwarp();
      if (has_missing) {
        this->Enumerate<kKind, kLeftDir>();
      }
    }
  }
};

// This kernel uses block_size == warp_size. Each thread has a large amount of work, and
// with a single warp, synchronisation is performed with warp intrinsics.
template <std::size_t kTargets, bool kHasCategorical>
__global__ __launch_bounds__(dh::WarpThreads()) void EvaluateSplitsKernel(
    common::Span<EvaluateSplitInputs const> nodes, EvaluateSplitSharedInputs shared,
    common::Span<bst_bin_t const> sorted_idx, TreeEvaluator::SplitEvaluator<EvalParam> evaluator,
    common::Span<GradientPairInt64> scratch, common::Span<DeviceSplitCandidate> out) {
  using Enumerator = EvaluateSplitAgent<kTargets>;
  __shared__ typename Enumerator::TempStorage storage;
  __shared__ cub::Uninitialized<GradientPairInt64> carry_storage;
  DeviceSplitCandidate best;

  auto const lane = cuda::ptx::get_sreg_laneid();
  auto n_features = shared.max_active_feature;
  std::size_t nidx_in_set = blockIdx.x / n_features;
  auto const &node = nodes[nidx_in_set];
  // Features are sampled, some blocks may not have any feature to work on.
  auto fidx_in_set = blockIdx.x % n_features;
  if (fidx_in_set < node.feature_set.size()) {
    auto fidx = node.feature_set[fidx_in_set];
    auto n_targets = kTargets == common::dynamic_extent ? shared.Targets() : kTargets;
    auto feature_scratch =
        scratch.subspan(static_cast<std::size_t>(blockIdx.x) * n_targets, n_targets);
    // Multi-target scans use global scratch for their per-target carry.
    auto carry = kTargets == 1 ? common::Span{&carry_storage.Alias(), 1} : feature_scratch;
    auto node_sorted_idx = sorted_idx.empty()
                               ? nullptr
                               : sorted_idx.data() + nidx_in_set * shared.n_total_bins_per_target;
    Enumerator enumerator{node,  shared,          evaluator, fidx, node_sorted_idx,
                          carry, feature_scratch, &storage,  &best};

    if (kHasCategorical && shared.IsCategorical(fidx)) {
      if (shared.IsPartition(fidx)) {
        enumerator.template Run<SplitKind::kPartition>();
      } else {
        enumerator.template Run<SplitKind::kOneHot>();
      }
    } else {
      enumerator.template Run<SplitKind::kNumerical>();
    }
    if (lane == 0) {
      // Both scores are accumulated in double before their difference is stored in float.
      best.loss_chg = ThresholdLossChange(best.loss_chg, enumerator.parent_gain, n_targets);
    }
  }
  if (lane == 0) {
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

  bst_bin_t excluded = -1;
  if (split.kind == SplitKind::kOneHot) {
    if (split.dir == kLeftDir) {
      begin = split.bin;
      end = split.bin + 1;
    } else {
      excluded = split.bin;  // All other observed categories go to the left child.
    }
  } else if (IsBackward(split.kind, split.dir)) {
    begin = split.bin;
  } else {
    end = split.bin + 1;
  }

  for (std::size_t t = warp_idx; t < sums.size(); t += kWarps) {
    auto hist = input.histogram.data() + t * n_bins_per_targets;
    GradientPairInt64 local;
    for (std::int64_t i = static_cast<std::int64_t>(begin) + lane_idx; i < end;
         i += dh::WarpThreads()) {
      if (i != excluded) {
        local += LoadGpair(hist + (sorted_idx ? sorted_idx[i] : i));
      }
    }
    auto sum = SumT{storage[warp_idx]}.Sum(local);
    if (lane_idx == 0) {
      sums[t] = sum;
    }
    __syncwarp();
  }
}

// One block for each node. Wide datasets have many candidates per node, a single warp
// cannot saturate the memory bandwidth.
template <std::int32_t kBlockThreads>
__global__ __launch_bounds__(kBlockThreads) void FinalizeSplitsKernel(
    common::Span<EvaluateSplitInputs const> d_inputs, EvaluateSplitSharedInputs shared,
    common::Span<bst_bin_t const> d_sorted_idx, TreeEvaluator::SplitEvaluator<EvalParam> evaluator,
    common::Span<DeviceSplitCandidate const> d_splits,
    common::Span<GradientPairInt64 const> scratch, GPUHistEvaluator::NodeWeightBuffer d_weights,
    common::Span<GradientPairInt64> d_split_sums, common::Span<CatWordT> d_split_cats,
    std::size_t cat_storage_size, common::Span<GPUExpandEntry> out_splits) {
  using Key = cub::KeyValuePair<bst_feature_t, float>;
  using SplitMaxT = cub::BlockReduce<Key, kBlockThreads>;
  __shared__ typename SplitMaxT::TempStorage storage;

  std::size_t nidx_in_set = blockIdx.x;
  auto n_features = shared.max_active_feature;
  auto tid = threadIdx.x;
  auto node_splits = d_splits.subspan(nidx_in_set * n_features, n_features);
  // ArgMax breaks gain ties by position. Sampled features are sorted, so the lower ID wins ties.
  Key best{n_features, -std::numeric_limits<float>::infinity()};
  for (std::size_t fi = tid; fi < n_features; fi += kBlockThreads) {
    best = cub::ArgMax{}(best, Key{static_cast<bst_feature_t>(fi), node_splits[fi].loss_chg});
  }
  best = SplitMaxT{storage}.Reduce(best, cub::ArgMax{});
  auto n_targets = shared.Targets();
  auto const &input = d_inputs[nidx_in_set];
  auto nidx = input.nidx;
  auto split_sum = d_split_sums.subspan(static_cast<std::size_t>(nidx) * n_targets, n_targets);
  if (n_targets > 1) {
    __shared__ bst_feature_t winner;
    if (tid == 0) {
      winner = best.key;
    }
    __syncthreads();
    if (winner < n_features && node_splits[winner].bin >= 0) {
      auto candidate = node_splits[winner];
      auto fidx = input.feature_set[winner];
      auto sorted = candidate.kind == SplitKind::kPartition
                        ? d_sorted_idx.data() + nidx_in_set * shared.n_total_bins_per_target
                        : nullptr;
      RestoreBest<kBlockThreads>(input, shared.n_total_bins_per_target, candidate,
                                 shared.feature_segments[fidx], shared.feature_segments[fidx + 1],
                                 sorted, split_sum);
    }
    __syncthreads();
  }
  if (tid != 0) {
    return;
  }

  auto const &param = shared.param;
  auto roundings = shared.roundings;

  // The base weight is required even when no valid split is found.
  auto base_weight = d_weights.Base(nidx);
  double parent_hess = 0;
  for (bst_target_t t = 0; t < n_targets; ++t) {
    auto g = roundings[t].ToFloatingPoint(input.parent_sum[t]);
    base_weight[t] = evaluator.CalcWeight(nidx, t, param, g);
    parent_hess += g.GetHess();
  }
  GPUExpandEntry entry{nidx, input.depth};
  if (best.key >= n_features || node_splits[best.key].bin < 0) {
    // Keep the total Hessian for a node with no valid split.
    entry.left_hess = parent_hess;
    out_splits[nidx_in_set] = entry;
    return;
  }

  auto const split = node_splits[best.key];
  auto fidx = input.feature_set[best.key];
  entry.split = split;
  entry.findex = fidx;
  if (n_targets == 1) {
    split_sum[0] = scratch[nidx_in_set * n_features + best.key];
  }
  entry.child_sum = split_sum;
  if (split.IsCategorical()) {
    entry.fvalue = std::numeric_limits<float>::quiet_NaN();
    auto node_cats = d_split_cats.subspan(nidx * cat_storage_size, cat_storage_size);
    thrust::fill_n(thrust::seq, node_cats.data(), node_cats.size(), CatWordT{0});
    common::CatBitField cats{node_cats};
    if (split.kind == SplitKind::kOneHot) {
      cats.Set(common::AsCat(shared.feature_values[split.bin]));
    } else {
      auto f_begin = shared.feature_segments[fidx];
      auto f_sorted_idx = d_sorted_idx.subspan(
          nidx_in_set * shared.n_total_bins_per_target + f_begin, shared.FeatureBins(fidx));
      // Categories at the beginning of the sorted order go to the right.
      auto partition = split.bin - static_cast<bst_bin_t>(f_begin) + (split.dir == kLeftDir);
      for (bst_bin_t i = 0; i < partition; ++i) {
        cats.Set(common::AsCat(shared.feature_values[f_sorted_idx[i]]));
      }
    }
  } else if (split.dir == kRightDir) {
    entry.fvalue = shared.feature_values[split.bin];
  } else {
    auto begin = static_cast<bst_bin_t>(shared.feature_segments[fidx]);
    entry.fvalue = split.bin == begin ? -std::numeric_limits<float>::infinity()
                                      : shared.feature_values[split.bin - 1];
  }

  auto left_weight = d_weights.Left(nidx);
  auto right_weight = d_weights.Right(nidx);
  for (bst_target_t t = 0; t < n_targets; ++t) {
    auto child = roundings[t].ToFloatingPoint(split_sum[t]);
    auto sibling = roundings[t].ToFloatingPoint(input.parent_sum[t] - split_sum[t]);
    auto const &left = split.dir == kRightDir ? child : sibling;
    auto const &right = split.dir == kRightDir ? sibling : child;
    auto [lw, rw] = evaluator.CalcSplitWeights(param, nidx, fidx, t, left, right);
    left_weight[t] = lw;
    right_weight[t] = rw;
    entry.left_hess += left.GetHess();
    entry.right_hess += right.GetHess();
  }
  out_splits[nidx_in_set] = entry;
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

  // Find the best split for each feature. Empty workers in distributed training have no
  // feature and produce no valid split.
  std::size_t n_blocks = static_cast<std::size_t>(n_nodes) * n_features;
  dh::CachingDeviceUVector<DeviceSplitCandidate> d_splits(n_blocks);
  this->scratch_.clear();
  this->scratch_.resize(n_blocks * n_targets);
  auto launch = [&](auto targets, auto has_cat) {
    auto kernel = EvaluateSplitsKernel<decltype(targets)::value, decltype(has_cat)::value>;
    CHECK_LE(n_blocks, std::numeric_limits<std::uint32_t>::max());
    dh::LaunchKernel{static_cast<std::uint32_t>(n_blocks), dh::WarpThreads(), 0,  // NOLINT
                     ctx->CUDACtx()->Stream()}(kernel, d_inputs, shared_inputs, d_sorted_idx,
                                               evaluator, dh::ToSpan(this->scratch_),
                                               dh::ToSpan(d_splits));
  };
  auto dispatch = [&](auto targets) {
    if (shared_inputs.cat_storage_size > 0) {
      launch(targets, std::true_type{});
    } else {
      launch(targets, std::false_type{});
    }
  };
  if (n_targets == 1) {
    dispatch(std::integral_constant<std::size_t, 1>{});
  } else {
    dispatch(std::integral_constant<std::size_t, common::dynamic_extent>{});
  }

  // Find the best split for each node, then calculate and persist weights and categories.
  constexpr std::int32_t kFinalizeThreads = 1024;
  dh::LaunchKernel{n_nodes, kFinalizeThreads, 0, ctx->CUDACtx()->Stream()}(  // NOLINT
      FinalizeSplitsKernel<kFinalizeThreads>, d_inputs, shared_inputs, d_sorted_idx, evaluator,
      dh::ToSpan(d_splits), dh::ToSpan(this->scratch_), this->GetNodeWeights(),
      dh::ToSpan(this->split_sums_), dh::ToSpan(this->split_cats_), this->node_cat_storage_size_,
      out_splits);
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

  // Assign the node sums for the next evaluation. Use the persistent split sums instead of
  // the candidate's child sum, which can be stale in the loss-guide policy.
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
