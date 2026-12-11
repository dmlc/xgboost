/**
 * Copyright 2026, XGBoost Contributors
 */
#pragma once

#include <cstddef>
#include <set>
#include <unordered_map>
#include <vector>

#include "../driver.h"
#include "expand_entry.cuh"

namespace xgboost::tree {
class GPUDriver : public Driver<GPUExpandEntry> {
  using Base = Driver<GPUExpandEntry>;

  struct HigherGain {
    bool operator()(GPUExpandEntry const& l, GPUExpandEntry const& r) const {
      return LossGuide(r, l);
    }
  };

  std::size_t const max_pending_;
  std::size_t const max_batch_;
  // Unprepared leaves, including descendants whose parents have yet to commit.
  std::set<GPUExpandEntry, HigherGain> frontier_;
  // Reserve two result slots per speculative parent. Only commitment releases the pair.
  std::unordered_map<bst_node_t, GPUExpandEntry> held_;

 public:
  // Level and node sampling draw features during evaluation and require ordinary order.
  // An unlimited leaf budget (max_leaves == 0) supplies no finite lookahead allowance.
  explicit GPUDriver(TrainParam const& param, std::size_t split_targets, std::size_t targets, std::size_t max_batch = 256)
      : Base{param, split_targets, targets, max_batch},
        max_pending_{static_cast<std::size_t>(param.grow_policy == TrainParam::kLossGuide &&
                                                      param.colsample_bynode == 1.0f &&
                                                      param.colsample_bylevel == 1.0f
                                                  ? param.max_leaves / 2
                                                  : 0)},
        max_batch_{max_batch} {}

  template <typename Iter>
  void Push(Iter first, Iter last) {
    if (max_pending_ == 0) {
      Base::Push(first, last);
      return;
    }
    for (; first != last; ++first) {
      auto const& entry = *first;
      auto slot = held_.find(entry.work_id);
      if (slot != held_.end()) {
        slot->second = entry;
      } else if (entry.GetLossChange() > 0) {
        Base::Push(entry);
      }
      if (entry.GetLossChange() > 0) {
        frontier_.insert(entry);
      }
    }
  }

  void Push(std::vector<GPUExpandEntry> const& entries) {
    this->Push(entries.begin(), entries.end());
  }

  auto Pop() {
    auto batch = Base::Pop();
    auto& [accepted, evaluate] = batch;
    if (max_pending_ == 0 || accepted.empty()) {
      return batch;
    }

    auto const& winner = accepted.front();
    auto left = held_.find(winner.left_work_id);
    if (left != held_.end()) {
      for (auto id : {winner.left_work_id, winner.RightWorkId()}) {
        auto slot = held_.extract(id);
        CHECK(!slot.empty());
        auto const& child = slot.mapped();
        CHECK_EQ(child.work_id, id);
        if (child.GetLossChange() > 0) {
          Base::Push(child);
        }
      }
      evaluate.clear();
      return batch;
    }

    frontier_.erase(winner);
    // Fill an evaluation batch only when the committed path needs GPU work.
    if (!evaluate.empty()) {
      while (!frontier_.empty() && held_.size() / 2 < max_pending_ &&
             evaluate.size() < max_batch_) {
        auto node = frontier_.extract(frontier_.begin());
        auto const& entry = node.value();
        if (this->CanPrepare(entry)) {
          held_.try_emplace(entry.left_work_id);
          held_.try_emplace(entry.RightWorkId());
          evaluate.push_back(entry);
        }
      }
    }
    return batch;
  }
};
}  // namespace xgboost::tree
