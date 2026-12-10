/**
 * Copyright 2021-2026, XGBoost Contributors
 */
#pragma once

#include <xgboost/span.h>

#include <algorithm>   // for min
#include <cstddef>     // for size_t
#include <functional>  // for function
#include <limits>      // for numeric_limits
#include <queue>       // for priority_queue
#include <utility>     // for move
#include <vector>      // for vector

#include "./param.h"  // for TrainParam

namespace xgboost::tree {
/** @brief Calibrate the split threshold to the dimension of the projected gains. */
inline TrainParam ScaleMinSplitLoss(TrainParam param, bst_target_t n_split_targets,
                                    bst_target_t n_targets) {
  param.min_split_loss *= static_cast<float>(n_split_targets) / n_targets;
  return param;
}

template <typename ExpandEntryT>
bool DepthWise(ExpandEntryT const& lhs, ExpandEntryT const& rhs) {
  return lhs.GetNodeId() > rhs.GetNodeId();  // favor small depth
}

template <typename ExpandEntryT>
bool LossGuide(ExpandEntryT const& lhs, ExpandEntryT const& rhs) {
  if (lhs.GetLossChange() == rhs.GetLossChange()) {
    return lhs.GetNodeId() > rhs.GetNodeId();  // favor small timestamp
  } else {
    return lhs.GetLossChange() < rhs.GetLossChange();  // favor large loss_chg
  }
}

template <typename ExpandEntryT>
[[nodiscard]] bool IsValidExpandEntry(ExpandEntryT const& entry, TrainParam const& param,
                                      bst_node_t num_leaves) {
  auto loss_chg = entry.GetLossChange();
  if (!(loss_chg > 0.0f)) {  // Use !(a > b) to handle NaN and whatnot.
    return false;
  }
  if (loss_chg < param.min_split_loss) {
    return false;
  }
  if (param.max_depth > 0 && entry.depth == param.max_depth) {
    return false;
  }
  if (param.max_leaves > 0 && num_leaves == param.max_leaves) {
    return false;
  }
  return true;
}

// Drives execution of tree building on device
template <typename ExpandEntryT>
class Driver {
  using ExpandQueue =
      std::priority_queue<ExpandEntryT, std::vector<ExpandEntryT>,
                          std::function<bool(ExpandEntryT const&, ExpandEntryT const&)>>;

 public:
  explicit Driver(TrainParam param, std::size_t max_node_batch_size = 256)
      : param_(param),
        max_node_batch_size_(max_node_batch_size),
        queue_(param.grow_policy == TrainParam::kDepthWise ? DepthWise<ExpandEntryT>
                                                           : LossGuide<ExpandEntryT>) {
    CHECK_GT(max_node_batch_size, 0);
  }
  template <typename EntryIterT>
  void Push(EntryIterT begin, EntryIterT end) {
    for (auto it = begin; it != end; ++it) {
      const ExpandEntryT& e = *it;
      if (e.GetLossChange() > 0.0f) {
        queue_.push(e);
      }
    }
  }
  void Push(const std::vector<ExpandEntryT>& entries) {
    this->Push(entries.begin(), entries.end());
  }
  void Push(ExpandEntryT const& e) { queue_.push(e); }

  [[nodiscard]] bool IsValid(ExpandEntryT const& entry) const {
    return IsValidExpandEntry(entry, param_, num_leaves_);
  }

  bool IsEmpty() const { return next_ == pending_.size() && queue_.empty(); }

  // Can a child of this entry still be expanded?
  // can be used to avoid extra work
  bool IsChildValid(ExpandEntryT const& parent_entry) {
    if (param_.max_depth > 0 && parent_entry.depth + 1 >= param_.max_depth) return false;
    if (param_.max_leaves > 0 && num_leaves_ >= param_.max_leaves) return false;
    return true;
  }

  // Keep both siblings for histogram subtraction if either can be split again.
  bool IsChildValid(ExpandEntryT const& parent_entry, double left_hess, double right_hess) {
    auto min_hess = 2.0 * param_.min_child_weight;
    return this->IsChildValid(parent_entry) && (left_hess >= min_hess || right_hess >= min_hess);
  }

  // Select splits and count leaves for the entire group before returning work to the updater.
  // This keeps max_leaves and child feature sampling independent of the workspace capacity.
  [[nodiscard]] std::vector<ExpandEntryT> Pop(
      std::size_t capacity = std::numeric_limits<std::size_t>::max()) {
    CHECK_GT(capacity, 0);
    if (next_ == pending_.size()) {
      auto group = this->PopGroup();
      // Terminal groups only apply their splits and need no child histograms.
      if (group.size() <= capacity || !this->IsChildValid(group.front())) {
        return group;
      }
      pending_ = std::move(group);
      next_ = 0;
    }
    auto begin = pending_.cbegin() + next_;
    auto size = std::min(capacity, pending_.size() - next_);
    next_ += size;
    return {begin, begin + size};
  }

 private:
  std::vector<ExpandEntryT> PopGroup() {
    if (queue_.empty()) return {};
    // Return a single entry for loss guided mode
    if (param_.grow_policy == TrainParam::kLossGuide) {
      ExpandEntryT e = queue_.top();
      queue_.pop();

      if (this->IsValid(e)) {
        num_leaves_++;
        return {e};
      } else {
        return {};
      }
    }
    // Return nodes on same level for depth wise
    while (!queue_.empty()) {
      std::vector<ExpandEntryT> result;
      ExpandEntryT e = queue_.top();
      int level = e.depth;
      while (e.depth == level && !queue_.empty() && result.size() < max_node_batch_size_) {
        queue_.pop();
        if (this->IsValid(e)) {
          num_leaves_++;
          result.emplace_back(e);
        }

        if (!queue_.empty()) {
          e = queue_.top();
        }
      }
      if (!result.empty()) {
        return result;
      }
    }
    return {};
  }

  std::vector<ExpandEntryT> pending_;
  std::size_t next_{0};
  TrainParam param_;
  bst_node_t num_leaves_ = 1;
  std::size_t max_node_batch_size_;
  ExpandQueue queue_;
};
}  // namespace xgboost::tree
