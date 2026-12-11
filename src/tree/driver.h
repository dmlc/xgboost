/**
 * Copyright 2021-2026, XGBoost Contributors
 */
#pragma once

#include <xgboost/span.h>

#include <cstddef>     // for size_t
#include <functional>  // for function
#include <memory>
#include <queue>  // for priority_queue
#include <set>
#include <unordered_map>
#include <utility>  // for move
#include <vector>   // for vector

#include "./param.h"  // for TrainParam

namespace xgboost::tree {
template <typename ExpandEntryT>
bool DepthWise(ExpandEntryT const& lhs, ExpandEntryT const& rhs) {
  return lhs.GetQueueOrder() > rhs.GetQueueOrder();  // favor small depth
}

template <typename ExpandEntryT>
bool LossGuide(ExpandEntryT const& lhs, ExpandEntryT const& rhs) {
  if (lhs.GetLossChange() == rhs.GetLossChange()) {
    return lhs.GetQueueOrder() > rhs.GetQueueOrder();  // favor small timestamp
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

// Select this constructor for updaters that can evaluate children before tree commitment.
struct EnableLookahead {};

struct SplitWorkIds {
  bst_node_t parent, left, right;
};

// Entries used with lookahead supply stable work IDs for both children before commitment.
template <typename Entry>
class LossGuideLookahead {
  struct HigherGain {
    bool operator()(Entry const& l, Entry const& r) const { return LossGuide(r, l); }
  };

  SplitWorkIds (*ids_)(Entry const&);
  std::size_t const max_pending_;
  // Unprepared leaves, including descendants whose parents have yet to commit.
  std::set<Entry, HigherGain> frontier_;
  // Reserve two result slots per speculative parent. Only commitment releases the pair.
  std::unordered_map<bst_node_t, Entry> held_;

 public:
  LossGuideLookahead(std::size_t max_pending, SplitWorkIds (*ids)(Entry const&))
      : ids_{ids}, max_pending_{max_pending} {}

  bool Ready(Entry const& entry) {
    auto slot = held_.find(ids_(entry).parent);
    if (slot != held_.end()) {
      slot->second = entry;
    }
    if (entry.GetLossChange() > 0) {
      frontier_.insert(entry);
    }
    return slot == held_.end();
  }

  template <typename Batch, typename Queue, typename CanPrepare>
  void Prepare(Batch* batch, Queue* queue, CanPrepare can_prepare, std::size_t max_batch) {
    auto& [accepted, evaluate] = *batch;
    if (accepted.empty()) {
      return;
    }
    auto const& winner = accepted.front();
    auto winner_ids = ids_(winner);
    auto left = held_.find(winner_ids.left);
    if (left != held_.end()) {
      for (auto id : {winner_ids.left, winner_ids.right}) {
        auto slot = held_.extract(id);
        CHECK(!slot.empty());
        auto const& child = slot.mapped();
        CHECK_EQ(ids_(child).parent, id);
        if (child.GetLossChange() > 0) {
          queue->push(child);
        }
      }
      evaluate.clear();
      return;
    }

    frontier_.erase(winner);
    // Fill an evaluation batch only when the committed path needs child evaluation.
    if (!evaluate.empty()) {
      while (!frontier_.empty() && held_.size() / 2 < max_pending_ && evaluate.size() < max_batch) {
        auto node = frontier_.extract(frontier_.begin());
        auto const& entry = node.value();
        if (can_prepare(entry)) {
          auto ids = ids_(entry);
          held_.try_emplace(ids.left);
          held_.try_emplace(ids.right);
          evaluate.push_back(entry);
        }
      }
    }
  }
};

// Drives execution of tree building on device
template <typename ExpandEntryT>
class Driver {
  using ExpandQueue =
      std::priority_queue<ExpandEntryT, std::vector<ExpandEntryT>,
                          std::function<bool(ExpandEntryT const&, ExpandEntryT const&)>>;

 public:
  struct Batch {
    std::vector<ExpandEntryT> accepted;
    std::vector<ExpandEntryT> evaluate;
  };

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
    // Projected gains sum over the split targets, so scale their threshold by the same ratio.
    param_.min_split_loss *= static_cast<float>(n_split_targets) / n_targets;
  }
  Driver(TrainParam param, std::size_t n_split_targets, std::size_t n_targets, EnableLookahead,
         std::size_t max_node_batch_size = 256)
      : Driver{param, n_split_targets, n_targets, max_node_batch_size} {
    // Per-level and per-node sampling must consume random draws in ordinary order.
    if (param.grow_policy == TrainParam::kLossGuide && param.max_leaves >= 2 &&
        param.colsample_bynode == 1.0f && param.colsample_bylevel == 1.0f) {
      lookahead_ = std::make_unique<LossGuideLookahead<ExpandEntryT>>(
          param.max_leaves / 2, [](ExpandEntryT const& e) -> SplitWorkIds {
            return {e.work_id, e.left_work_id, e.RightWorkId()};
          });
    }
  }

  template <typename EntryIterT>
  void Push(EntryIterT begin, EntryIterT end) {
    for (auto it = begin; it != end; ++it) {
      const ExpandEntryT& e = *it;
      if ((!lookahead_ || lookahead_->Ready(e)) && e.GetLossChange() > 0.0f) {
        queue_.push(e);
      }
    }
  }
  void Push(const std::vector<ExpandEntryT>& entries) {
    this->Push(entries.begin(), entries.end());
  }
  void Push(ExpandEntryT const& e) {
    if (!lookahead_ || lookahead_->Ready(e)) {
      queue_.push(e);
    }
  }

  bool IsEmpty() { return queue_.empty(); }

  /**
   * @brief Pop one candidate for lossguide or a batch at the same depth for depthwise growth.
   * @return A batch with two lists in selection order:
   *   - `accepted` contains the splits to apply to the tree.
   *   - `evaluate` contains the parents from `accepted` whose children should be evaluated
   *     for further splitting. Both siblings are processed together for histogram subtraction.
   *
   * With lookahead, evaluate can also contain uncommitted parents, or omit parents whose
   * children have already been evaluated. Only accepted splits enter the tree.
   *
   * Child eligibility uses the leaf count after accepting the whole batch. A batch that fills
   * the leaf budget can therefore have accepted splits and an empty evaluation list.
   */
  Batch Pop() {
    Batch batch;
    auto pop_one = [&] {
      auto entry = queue_.top();
      queue_.pop();
      if (IsValidExpandEntry(entry, param_, num_leaves_)) {
        ++num_leaves_;
        batch.accepted.push_back(std::move(entry));
      }
    };
    if (param_.grow_policy == TrainParam::kLossGuide) {
      if (!queue_.empty()) {
        pop_one();
      }
    } else {
      while (!queue_.empty() && batch.accepted.empty()) {
        auto depth = queue_.top().depth;
        do {
          pop_one();
        } while (!queue_.empty() && queue_.top().depth == depth &&
                 batch.accepted.size() < max_node_batch_size_);
      }
    }

    for (auto const& entry : batch.accepted) {
      if (this->IsChildValid(entry)) {
        batch.evaluate.push_back(entry);
      }
    }
    if (lookahead_) {
      lookahead_->Prepare(
          &batch, &queue_,
          [&](auto const& entry) {
            return IsValidExpandEntry(entry, param_, num_leaves_ + 1) && this->IsChildValid(entry);
          },
          max_node_batch_size_);
    }
    return batch;
  }

 private:
  bool IsChildValid(ExpandEntryT const& parent) const {
    if (param_.max_depth > 0 && parent.depth + 1 >= param_.max_depth) return false;
    if (param_.max_leaves > 0 && num_leaves_ >= param_.max_leaves) return false;
    auto [left, right] = parent.ChildHessians();
    return left >= min_child_hess_ || right >= min_child_hess_;
  }

  TrainParam param_;
  double min_child_hess_;
  bst_node_t num_leaves_ = 1;
  std::size_t max_node_batch_size_;
  ExpandQueue queue_;
  std::unique_ptr<LossGuideLookahead<ExpandEntryT>> lookahead_;
};
}  // namespace xgboost::tree
