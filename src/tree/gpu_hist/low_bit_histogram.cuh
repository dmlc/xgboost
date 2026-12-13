/**
 * Copyright 2026, XGBoost Contributors
 */
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <vector>

#include "../../common/common.h"  // for DivRoundUp
#include "../../common/cuda_context.cuh"
#include "../../common/device_helpers.cuh"
#include "../../common/device_vector.cuh"  // for CachingDeviceUVector
#include "packed_hist.cuh"
#include "xgboost/tree_model.h"

namespace xgboost::tree {
// Packed children can use a smaller word than their parent. Give the children separate
// storage so the subtraction kernel can safely read and narrow every bin in parallel.
class LowBitHistograms {
  // Grow by blocks so that live views stay valid. Recycle a slot only after its last
  // reader has been enqueued on the training stream.
  struct Pool {
    std::vector<dh::CachingDeviceUVector<std::int64_t>> blocks;
    std::vector<std::int64_t*> free_slots;
    std::size_t capacity{0};

    void Reserve(std::size_t count, std::size_t stride, std::size_t cache_limit) {
      if (free_slots.size() >= count) {
        return;
      }
      auto growth = capacity < cache_limit ? std::min(capacity, cache_limit - capacity) : 0;
      auto slots = std::max(count - free_slots.size(), growth);
      CHECK_LE(slots, std::numeric_limits<std::size_t>::max() / sizeof(std::int64_t) / stride);
      auto& block = blocks.emplace_back(slots * stride);
      capacity += slots;
      free_slots.reserve(capacity);
      for (auto i = slots; i != 0; --i) {
        free_slots.push_back(block.data() + (i - 1) * stride);
      }
    }
  };

  static constexpr std::size_t kWidths = 3;
  std::array<Pool, kWidths> pools_;
  std::map<bst_node_t, packed_hist::HistogramView> nodes_;
  std::size_t n_total_bins_{0};
  std::size_t max_cached_nodes_{0};

  static std::size_t PoolIndex(std::uint8_t bits) {
    if (bits == 16) {
      return 0;
    }
    return bits == 64 ? 2 : 1;
  }

  void Recycle(packed_hist::HistogramView hist) {
    pools_[PoolIndex(hist.bits)].free_slots.push_back(hist.words);
  }

 public:
  struct Allocation {
    bst_node_t nidx;
    std::uint8_t bits;
    // A cached subtraction parent overwrites its sibling. All other destinations accumulate.
    bst_node_t subtract_parent{RegTree::kInvalidNodeId};
  };

  void Reset(std::size_t n_total_bins, std::size_t max_cached_nodes) {
    if (n_total_bins_ == n_total_bins && max_cached_nodes_ == max_cached_nodes) {
      for (auto const& [nidx, hist] : nodes_) {
        this->Recycle(hist);
      }
    } else {
      pools_ = {};
    }
    nodes_.clear();
    n_total_bins_ = n_total_bins;
    max_cached_nodes_ = max_cached_nodes;
  }

  void Allocate(Context const* ctx, std::vector<Allocation> const& batch) {
    if (batch.empty()) {
      return;
    }
    std::array<std::size_t, kWidths> counts{};
    for (auto const& node : batch) {
      ++counts[PoolIndex(node.bits)];
    }
    // Align even an odd number of 16-bit gradient/Hessian pairs to a whole word.
    std::array<std::size_t, kWidths> strides{common::DivRoundUp(n_total_bins_, 2), n_total_bins_,
                                             n_total_bins_ * 2};
    for (std::size_t i = 0; i < kWidths; ++i) {
      pools_[i].Reserve(counts[i], std::max<std::size_t>(1, strides[i]), max_cached_nodes_);
    }

    std::vector<packed_hist::HistogramView> clear;
    clear.reserve(batch.size());
    for (auto const& node : batch) {
      auto& slots = pools_[PoolIndex(node.bits)].free_slots;
      packed_hist::HistogramView hist{slots.back(), node.bits};
      slots.pop_back();
      CHECK(nodes_.emplace(node.nidx, hist).second);
      if (!nodes_.count(node.subtract_parent)) {
        clear.push_back(hist);
      }
    }
    if (clear.empty() || n_total_bins_ == 0) {
      return;
    }
    auto stream = ctx->CUDACtx()->Stream();
    if (clear.size() == 1) {
      auto hist = clear.front();
      dh::safe_cuda(cudaMemsetAsync(hist.words, 0,
                                    strides[PoolIndex(hist.bits)] * sizeof(*hist.words), stream));
      return;
    }
    dh::TemporaryArray<packed_hist::HistogramView> destinations(clear.size());
    dh::CopyTo(clear, &destinations, stream);
    auto hists = destinations.data().get();
    auto n_total_bins = n_total_bins_;
    dh::LaunchN(n_total_bins * clear.size(), stream, [=] __device__(std::size_t idx) {
      hists[idx / n_total_bins].Store(idx % n_total_bins, GradientPairInt64{});
    });
  }

  [[nodiscard]] packed_hist::HistogramView Get(bst_node_t nidx) const { return nodes_.at(nidx); }

  // All subtraction descriptors are enqueued before the next allocation reuses these slots.
  [[nodiscard]] packed_hist::HistogramView TakeParent(bst_node_t nidx) {
    auto node = nodes_.extract(nidx);
    if (node.empty()) {
      return {};
    }
    auto view = node.mapped();
    this->Recycle(view);
    return view;
  }

  // Current candidates have already been evaluated. Evicted children can be rebuilt
  // later when the tree driver elects to split them.
  void Trim() {
    while (nodes_.size() > max_cached_nodes_) {
      this->Recycle(nodes_.begin()->second);
      nodes_.erase(nodes_.begin());
    }
  }
};
}  // namespace xgboost::tree
