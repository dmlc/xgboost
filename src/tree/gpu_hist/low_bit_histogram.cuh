/**
 * Copyright 2026, XGBoost Contributors
 */
#pragma once

#include <map>
#include <vector>

#include "../../common/cuda_context.cuh"
#include "../../common/device_helpers.cuh"
#include "packed_hist.cuh"

namespace xgboost::tree {
// Packed children can use a smaller word than their parent. Give the children separate
// storage so the subtraction kernel can safely read and narrow every bin in parallel.
class LowBitHistograms {
  struct Node {
    dh::CachingDeviceUVector<std::int64_t> data;
    std::uint8_t bits;
  };
  std::map<bst_node_t, Node> nodes_;
  std::size_t bins_{0};
  std::size_t max_cached_{0};

 public:
  void Reset(std::size_t bins, std::size_t max_cached) {
    nodes_.clear();
    bins_ = bins;
    max_cached_ = max_cached;
  }

  void Allocate(Context const* ctx, bst_node_t id, std::uint8_t bits) {
    auto [it, inserted] = nodes_.try_emplace(id);
    CHECK(inserted);
    auto& node = it->second;
    node.bits = bits;
    auto words = packed_hist::UseExpandedHist(bits)
                     ? bins_ * 2
                     : (packed_hist::Use16BitHist(bits) ? (bins_ + 1) / 2 : bins_);
    node.data.resize(words);
    dh::safe_cuda(cudaMemsetAsync(node.data.data(), 0, words * sizeof(std::int64_t),
                                  ctx->CUDACtx()->Stream()));
  }

  [[nodiscard]] packed_hist::HistogramView Get(bst_node_t id) {
    auto& node = nodes_.at(id);
    return {node.data.data(), node.bits};
  }

  std::vector<bst_node_t> Subtract(Context const* ctx, common::Span<bst_node_t const> parents,
                                   common::Span<bst_node_t const> built,
                                   common::Span<bst_node_t const> siblings) {
    std::vector<bst_node_t> missing;
    for (std::size_t i = 0; i < parents.size(); ++i) {
      if (!nodes_.count(parents[i])) {
        missing.push_back(siblings[i]);
        continue;
      }
      auto parent = Get(parents[i]), child = Get(built[i]), sibling = Get(siblings[i]);
      dh::LaunchN(bins_, ctx->CUDACtx()->Stream(), [=] __device__(std::size_t bin) {
        sibling.Store(bin, parent.Load(bin) - child.Load(bin));
      });
      nodes_.erase(parents[i]);
    }
    return missing;
  }

  // Current candidates have already been evaluated. Evicted children can be rebuilt
  // later when the tree driver elects to split them.
  void Trim() {
    while (nodes_.size() > max_cached_) {
      nodes_.erase(nodes_.begin());
    }
  }
};
}  // namespace xgboost::tree
