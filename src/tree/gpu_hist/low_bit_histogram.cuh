/**
 * Copyright 2026, XGBoost Contributors
 */
#pragma once

#include <algorithm>
#include <array>
#include <limits>
#include <map>
#include <vector>

#include "../../common/cuda_context.cuh"
#include "../../common/device_helpers.cuh"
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
  std::size_t bins_{0};
  std::size_t max_cached_{0};

  static std::size_t PoolIndex(std::uint8_t bits) { return bits == 16 ? 0 : (bits == 64 ? 2 : 1); }

  void Recycle(packed_hist::HistogramView hist) {
    pools_[PoolIndex(hist.bits)].free_slots.push_back(hist.words);
  }

 public:
  struct Allocation {
    bst_node_t id;
    std::uint8_t bits;
    // A cached subtraction parent overwrites its sibling. All other destinations accumulate.
    bst_node_t subtract_parent{RegTree::kInvalidNodeId};
  };

  void Reset(std::size_t bins, std::size_t max_cached) {
    if (bins_ == bins && max_cached_ == max_cached) {
      for (auto const& [id, hist] : nodes_) {
        this->Recycle(hist);
      }
    } else {
      pools_ = {};
    }
    nodes_.clear();
    bins_ = bins;
    max_cached_ = max_cached;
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
    std::array<std::size_t, kWidths> strides{(bins_ + 1) / 2, bins_, bins_ * 2};
    for (std::size_t i = 0; i < kWidths; ++i) {
      pools_[i].Reserve(counts[i], std::max<std::size_t>(1, strides[i]), max_cached_);
    }

    std::vector<packed_hist::HistogramView> clear;
    clear.reserve(batch.size());
    for (auto const& node : batch) {
      auto& slots = pools_[PoolIndex(node.bits)].free_slots;
      packed_hist::HistogramView hist{slots.back(), node.bits};
      slots.pop_back();
      CHECK(nodes_.emplace(node.id, hist).second);
      if (!nodes_.count(node.subtract_parent)) {
        clear.push_back(hist);
      }
    }
    if (clear.empty() || bins_ == 0) {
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
    auto bins = bins_;
    dh::LaunchN(bins * clear.size(), stream, [=] __device__(std::size_t idx) {
      hists[idx / bins].Store(idx % bins, GradientPairInt64{});
    });
  }

  [[nodiscard]] packed_hist::HistogramView Get(bst_node_t id) const { return nodes_.at(id); }

  // All subtraction descriptors are enqueued before the next allocation reuses these slots.
  packed_hist::HistogramView TakeParent(bst_node_t id) {
    auto node = nodes_.extract(id);
    if (node.empty()) {
      return {};
    }
    auto view = node.mapped();
    Recycle(view);
    return view;
  }

  // Current candidates have already been evaluated. Evicted children can be rebuilt
  // later when the tree driver elects to split them.
  void Trim() {
    while (nodes_.size() > max_cached_) {
      this->Recycle(nodes_.begin()->second);
      nodes_.erase(nodes_.begin());
    }
  }
};
}  // namespace xgboost::tree
