/**
 * Copyright 2021-2026, XGBoost Contributors
 */
#pragma once

#include <xgboost/span.h>

#include <cstddef>     // for size_t
#include <functional>  // for function
#include <queue>       // for priority_queue
#include <utility>     // for make_pair, move
#include <vector>      // for vector

#include "./param.h"  // for TrainParam

namespace xgboost::tree {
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
      : Driver(param, 1, 1, max_node_batch_size) {}
  Driver(TrainParam param, std::size_t n_split_targets, std::size_t n_targets,
         std::size_t max_node_batch_size = 256)
      : param_(param),
        // Entries store summed Hessians. Each grandchild must meet min_child_weight on average.
        min_child_hess_{2.0 * param.min_child_weight * n_split_targets},
        max_node_batch_size_(max_node_batch_size),
        queue_(param.grow_policy == TrainParam::kDepthWise ? DepthWise<ExpandEntryT>
                                                           : LossGuide<ExpandEntryT>) {
    CHECK_GT(max_node_batch_size, 0);
    CHECK_GT(n_split_targets, 0);
    CHECK_GE(n_targets, n_split_targets);
    param_.min_split_loss *= static_cast<float>(n_split_targets) / n_targets;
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

  bool IsEmpty() { return queue_.empty(); }

  // Can a child of this entry still be expanded?
  // can be used to avoid extra work
  bool IsChildValid(ExpandEntryT const& parent_entry) {
    if (param_.max_depth > 0 && parent_entry.depth + 1 >= param_.max_depth) return false;
    if (param_.max_leaves > 0 && num_leaves_ >= param_.max_leaves) return false;
    return true;
  }

  // Keep both siblings for histogram subtraction if either can be split again.
  bool IsChildValid(ExpandEntryT const& parent_entry, double left_hess, double right_hess) {
    return this->IsChildValid(parent_entry) && this->HasChildWeight(left_hess, right_hess);
  }

  /**
   * @brief Pop one candidate for lossguide or a batch at the same depth for depthwise growth.
   * @return A pair of lists in selection order:
   *   - `accepted` contains the splits to apply to the tree.
   *   - `evaluate` contains the parents from `accepted` whose children should be evaluated
   *     for further splitting. Both siblings are processed together for histogram subtraction.
   *
   * Child eligibility uses the leaf count after accepting the whole batch. A batch that fills
   * the leaf budget can therefore have accepted splits and an empty evaluation list.
   */
  auto Pop() {
    std::vector<ExpandEntryT> accepted;
    auto pop_one = [&] {
      auto entry = queue_.top();
      queue_.pop();
      if (IsValidExpandEntry(entry, param_, num_leaves_)) {
        ++num_leaves_;
        accepted.push_back(std::move(entry));
      }
    };
    if (param_.grow_policy == TrainParam::kLossGuide) {
      if (!queue_.empty()) {
        pop_one();
      }
    } else {
      while (!queue_.empty() && accepted.empty()) {
        auto depth = queue_.top().depth;
        do {
          pop_one();
        } while (!queue_.empty() && queue_.top().depth == depth &&
                 accepted.size() < max_node_batch_size_);
      }
    }

    std::vector<ExpandEntryT> evaluate;
    for (auto const& entry : accepted) {
      if (!this->IsChildValid(entry)) {
        continue;
      }
      auto [left, right] = entry.ChildHessians();
      if (this->HasChildWeight(left, right)) {
        evaluate.push_back(entry);
      }
    }
    return std::make_pair(std::move(accepted), std::move(evaluate));
  }

 private:
  bool HasChildWeight(double left, double right) const {
    return left >= min_child_hess_ || right >= min_child_hess_;
  }

  TrainParam param_;
  double min_child_hess_;
  bst_node_t num_leaves_ = 1;
  std::size_t max_node_batch_size_;
  ExpandQueue queue_;
};
}  // namespace xgboost::tree
