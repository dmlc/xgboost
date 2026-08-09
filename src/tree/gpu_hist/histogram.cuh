/**
 * Copyright 2020-2026, XGBoost Contributors
 */
#pragma once

#include <algorithm>     // for clamp
#include <cstddef>       // for size_t
#include <cstdint>       // for int32_t
#include <cuda/std/bit>  // for bit_cast
#include <map>           // for map
#include <memory>        // for unique_ptr
#include <utility>       // for move
#include <vector>        // for vector

#include "../../common/cuda_context.cuh"    // for CUDAContext
#include "../../common/device_helpers.cuh"  // for LaunchN
#include "../../common/device_vector.cuh"   // for device_vector
#include "../../data/ellpack_page.cuh"      // for EllpackDeviceAccessor
#include "feature_groups.cuh"               // for FeatureGroups
#include "xgboost/base.h"                   // for GradientPair, GradientPairInt64
#include "xgboost/context.h"                // for Context
#include "xgboost/span.h"                   // for Span

namespace xgboost::tree {
// Shared-memory budget per block for the architecture's histogram launch bounds.
[[nodiscard]] std::size_t HistShmemBytes(std::int32_t device);

// Load a 16-byte-aligned quantized gradient pair with a single vector load.
XGBOOST_DEV_INLINE GradientPairInt64 LoadGpair(GradientPairInt64 const* XGBOOST_RESTRICT ptr) {
  static_assert(sizeof(int4) == sizeof(GradientPairInt64));
  return cuda::std::bit_cast<GradientPairInt64>(*reinterpret_cast<int4 const*>(ptr));
}

/**
 * @brief An atomicAdd designed for gradient pair with better performance.  For general
 *        int64_t atomicAdd, one can simply cast it to unsigned long long. Exposed for testing.
 *        Separate low/high pointers allow a structure-of-arrays shared-memory layout.
 */
XGBOOST_DEV_INLINE void AtomicAdd64As32(uint32_t* y_low, uint32_t* y_high, int64_t src) {
  auto cast_src = reinterpret_cast<uint64_t*>(&src);

  uint32_t const x_low = static_cast<uint32_t>(src);
  uint32_t const x_high = (*cast_src) >> 32;

  auto const old = atomicAdd(y_low, x_low);
  uint32_t const carry = old > (std::numeric_limits<uint32_t>::max() - x_low) ? 1 : 0;
  uint32_t const sig = x_high + carry;
  atomicAdd(y_high, sig);
}

namespace cuda_impl {
// Start with about 16mb
std::size_t constexpr DftReserveSize() { return 1 << 22; }

// An entry is one stored ELLPACK bin index or missing marker.
// A segment contains one node's entries for one feature group, shared across targets.
// A sub-segment is a contiguous range of entries processed by a single CUDA block.
// A wave is enough blocks to fill the GPU's estimated concurrent block capacity once.
// A flush adds a block's shared-memory histogram to the global histogram.

// Wave target for load balance; determines the minimum entries per sub-segment.
inline constexpr std::size_t kTargetWaves = 32;
// Minimum wave target; limits entries per sub-segment even when the flush budget cannot be met.
inline constexpr std::size_t kMinWaves = 4;
// Histogram payload flushed across targets, as a percent of ELLPACK entry bytes counted once.
inline constexpr std::size_t kMaxFlushPercent = 25;

/**
 * @brief Choose entries per sub-segment to amortize histogram flushes The result is
 * rounded to whole tiles.
 *
 * @param n_total_entries            Entries across all nodes and feature groups, counted once for all
 *                                   targets.
 * @param entries_per_tile           Entries per full tile; equal to threads per block.
 * @param n_resident_blks_per_target Estimated share of concurrent GPU blocks per target, at least one.
 * @param n_targets                  Number of outputs being trained.
 * @param hist_bytes_per_block       Largest feature group's bin count times sizeof(GradientPairInt64),
 *                                   for one target; zero for global accumulation.
 * @param symbol_bits                Bits per ELLPACK symbol.
 */
[[nodiscard]] bst_idx_t SliceSegment(bst_idx_t n_total_entries, std::size_t entries_per_tile,
                                     std::size_t n_resident_blks_per_target, bst_target_t n_targets,
                                     std::size_t hist_bytes_per_block, std::uint32_t symbol_bits);

}  // namespace cuda_impl

/**
 * @brief Data storage for node histograms on device. Automatically expands.
 *
 * @author  Rory
 * @date    28/07/2018
 */
class DeviceHistogramStorage {
 private:
  using GradientSumT = GradientPairInt64;
  using Buffer = dh::device_vector<GradientSumT::ValueT>;
  std::size_t max_cached_nodes_{0};
  /** @brief Map nidx to starting index of its histogram. */
  std::map<int, size_t> nidx_map_;
  // Large buffer caching histograms. Histograms are zeroed when allocated, not on reset.
  Buffer data_;
  // Reusable scratch space for a batch that does not fit in the persistent cache.
  Buffer overflow_;
  std::map<int, size_t> overflow_nidx_map_;
  // The total number of bins across all features and targets
  bst_bin_t n_total_bins_;
  static constexpr std::size_t kNumItemsInGradientSum =
      sizeof(GradientSumT) / sizeof(typename GradientSumT::ValueT);
  static_assert(kNumItemsInGradientSum == 2, "Number of items in gradient type should be 2.");

  [[nodiscard]] bool FitsInCache(std::size_t count) const {
    return nidx_map_.size() + count <= max_cached_nodes_;
  }

  [[nodiscard]] common::Span<GradientSumT> HistogramAt(Buffer& buffer, std::size_t offset) const {
    auto ptr = buffer.data().get() + offset;
    return {reinterpret_cast<GradientSumT*>(ptr), static_cast<std::size_t>(n_total_bins_)};
  }

 public:
  explicit DeviceHistogramStorage() { data_.reserve(cuda_impl::DftReserveSize()); }

  void Reset(bst_bin_t n_total_bins, std::size_t max_cached_nodes) {
    this->n_total_bins_ = n_total_bins;
    nidx_map_.clear();
    overflow_nidx_map_.clear();

    this->max_cached_nodes_ = max_cached_nodes;
  }

  [[nodiscard]] bool HistogramExists(bst_node_t nidx) const {
    return nidx_map_.find(nidx) != nidx_map_.cend() ||
           overflow_nidx_map_.find(nidx) != overflow_nidx_map_.cend();
  }
  [[nodiscard]] std::size_t OverflowCapacity() const { return overflow_.capacity(); }
  [[nodiscard]] int Bins() const { return n_total_bins_; }
  [[nodiscard]] size_t HistogramSize() const { return n_total_bins_ * kNumItemsInGradientSum; }
  dh::device_vector<typename GradientSumT::ValueT>& Data() { return data_; }

  void AllocateChildren(Context const* ctx, common::Span<bst_node_t const> parents,
                        std::vector<bst_node_t> const& build,
                        common::Span<bst_node_t const> siblings);

  // Transfer the parent's slot to the child computed by subtraction.
  [[nodiscard]] common::Span<GradientSumT> ReuseParent(bst_node_t parent, bst_node_t sibling) {
    auto it = nidx_map_.find(parent);
    bool const cached = it != nidx_map_.end();
    auto& offsets = cached ? nidx_map_ : overflow_nidx_map_;
    auto slot = cached ? offsets.extract(it) : offsets.extract(parent);
    if (slot.empty()) {
      return {};
    }
    auto offset = slot.mapped();
    slot.key() = sibling;
    CHECK(offsets.insert(std::move(slot)).inserted);
    return this->HistogramAt(cached ? data_ : overflow_, offset);
  }

  void AllocateHistograms(Context const* ctx, std::vector<bst_node_t> const& new_nidxs) {
    for (int nidx : new_nidxs) {
      CHECK(!HistogramExists(nidx));
    }
    CHECK_GT(n_total_bins_, 0);
    // Keep the entire batch contiguous for AllReduceHist.
    bool const cached = this->FitsInCache(new_nidxs.size());
    auto& offsets = cached ? nidx_map_ : overflow_nidx_map_;
    auto& buffer = cached ? data_ : overflow_;
    auto const hist_size = this->HistogramSize();
    auto const batch_size = new_nidxs.size() * hist_size;
    auto const start = cached ? offsets.size() * hist_size : 0;
    if (cached) {
      CHECK_GE(data_.size(), start);
      if (data_.size() < start + batch_size) {
        auto n_nodes = offsets.size() + new_nidxs.size();
        auto nodes = std::clamp(2 * (data_.size() / hist_size), n_nodes, max_cached_nodes_);
        // Thrust can double capacity on resize. Reserve exactly the bounded growth first.
        data_.reserve(nodes * hist_size);
        data_.resize(nodes * hist_size);
      }
    } else {
      overflow_nidx_map_.clear();
      if (batch_size > overflow_.size()) {
        // Discard the obsolete batch before growing to avoid copying it or doubling its capacity.
        Buffer{}.swap(overflow_);
        overflow_.resize(batch_size);
      }
    }

    CHECK_GE(buffer.size(), start + batch_size);
    for (auto nidx : new_nidxs) {
      CHECK(offsets.emplace(nidx, offsets.size() * hist_size).second);
    }
    auto d_data = buffer.data().get() + start;
    dh::LaunchN(batch_size, ctx->CUDACtx()->Stream(),
                [=] __device__(size_t idx) { d_data[idx] = 0; });
  }

  common::Span<GradientSumT> GetNodeHistogram(bst_node_t nidx) {
    if (auto it = nidx_map_.find(nidx); it != nidx_map_.end()) {
      return this->HistogramAt(data_, it->second);
    }
    auto it = overflow_nidx_map_.find(nidx);
    CHECK(it != overflow_nidx_map_.end());
    return this->HistogramAt(overflow_, it->second);
  }
};

struct HistKernel;

class DeviceHistogramBuilder {
  std::unique_ptr<HistKernel> p_impl_;
  DeviceHistogramStorage hist_;
  common::Monitor monitor_;

 public:
  explicit DeviceHistogramBuilder();
  ~DeviceHistogramBuilder();
  // TODO(jiamingy): use a type larger than bst_bin_t since we need to support multi-target.
  void Reset(Context const* ctx, std::size_t max_cached_hist_nodes, bst_bin_t n_total_bins,
             bool force_global_memory);
  // Build histogram for single target and single node, a wrapper of the batched version.
  void BuildHistogram(Context const* ctx, EllpackAccessor const& matrix,
                      FeatureGroups const& feature_groups,
                      common::Span<GradientPairInt64 const> gpair,
                      common::Span<std::uint32_t const> ridx,
                      common::Span<GradientPairInt64> histogram);
  /**
   * @brief Build histograms for multiple nodes and multiple targets.
   *
   * @param ridxs One span of row indices for each node, empty nodes are allowed.
   * @param hists One histogram for each node, must match `ridxs`.
   */
  void BuildHistogram(Context const* ctx, EllpackAccessor const& matrix,
                      FeatureGroups const& feature_groups,
                      linalg::MatrixView<GradientPairInt64 const> gpair,
                      std::vector<common::Span<std::uint32_t const>> const& ridxs,
                      std::vector<common::Span<GradientPairInt64>> const& hists);

  template <typename Bin>
  void BuildPackedHistogram(Context const* ctx, EllpackAccessor const& matrix,
                            FeatureGroups const& groups,
                            linalg::MatrixView<GradientPairInt64 const> gpair,
                            std::vector<common::Span<std::uint32_t const>> const& rows,
                            std::vector<common::Span<Bin>> const& hists);

  [[nodiscard]] auto GetNodeHistogram(bst_node_t nidx) { return hist_.GetNodeHistogram(nidx); }

  // num histograms is the number of contiguous histograms in memory to reduce over
  void AllReduceHist(Context const* ctx, bst_node_t nidx, std::size_t num_histograms);

  // Subtract built histograms in the surviving parent slots and return siblings that need building.
  [[nodiscard]] std::vector<bst_node_t> SubtractHist(Context const* ctx,
                                                     common::Span<bst_node_t const> parents,
                                                     common::Span<bst_node_t const> build,
                                                     common::Span<bst_node_t const> siblings);

  void AllocateHistograms(Context const* ctx, std::vector<bst_node_t> const& nodes) {
    this->monitor_.Start(__func__);
    this->hist_.AllocateHistograms(ctx, nodes);
    this->monitor_.Stop(__func__);
  }

  void AllocateChildren(Context const* ctx, common::Span<bst_node_t const> parents,
                        std::vector<bst_node_t> const& build,
                        common::Span<bst_node_t const> siblings) {
    this->monitor_.Start(__func__);
    this->hist_.AllocateChildren(ctx, parents, build, siblings);
    this->monitor_.Stop(__func__);
  }
};
}  // namespace xgboost::tree
