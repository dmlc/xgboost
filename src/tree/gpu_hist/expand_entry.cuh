/**
 * Copyright 2020-2026, XGBoost Contributors
 */
#ifndef EXPAND_ENTRY_CUH_
#define EXPAND_ENTRY_CUH_

#include <cstdint>  // for uint8_t
#include <limits>   // for numeric_limits
#include <utility>  // for pair

#include "xgboost/base.h"  // for bst_bin_t, bst_node_t

namespace xgboost::tree {
/**
 * @brief Default direction to be followed in case of missing values
 */
enum DefaultDirection : std::uint8_t {
  /** move to left child */
  kLeftDir = 0,
  /** move to right child */
  kRightDir
};

enum class SplitKind : std::uint8_t { kNumerical, kOneHot, kPartition };

// Best split for one feature of one node.
struct DeviceSplitCandidate {
  float loss_chg{-std::numeric_limits<float>::max()};
  // Winning bin, including the feature offset. Partition splits use sorted bin order.
  bst_bin_t bin{-1};
  DefaultDirection dir{kLeftDir};
  SplitKind kind{SplitKind::kNumerical};

  XGBOOST_DEV_INLINE void Update(float new_loss_chg, bst_bin_t bin, DefaultDirection dir,
                                 SplitKind kind) {
    if (new_loss_chg > this->loss_chg) {
      this->loss_chg = new_loss_chg;
      this->bin = bin;
      this->dir = dir;
      this->kind = kind;
    }
  }

  [[nodiscard]] XGBOOST_DEVICE bool IsCategorical() const { return kind != SplitKind::kNumerical; }
};
static_assert(sizeof(DeviceSplitCandidate) == 12);

/**
 * @brief Split entry for both scalar and vector leaves. Node weights and gradient sums are
 *        stored in the evaluator, indexed by work ID.
 */
struct GPUExpandEntry {
  bst_node_t work_id{0};
  bst_node_t depth{0};
  DeviceSplitCandidate split{};
  // Reserved during split evaluation, before the entry enters the queue.
  bst_node_t left_work_id{-1};
  // Sum of hessians across all targets for the left and right children.
  double left_hess{0};
  double right_hess{0};
  int findex{-1};
  // Cut value for numerical splits, NaN for categorical splits.
  float fvalue{0};

  [[nodiscard]] XGBOOST_DEVICE bst_node_t RightWorkId() const { return left_work_id + 1; }

  [[nodiscard]] std::pair<double, double> ChildHessians() const { return {left_hess, right_hess}; }
  [[nodiscard]] float GetLossChange() const { return split.loss_chg; }
  // Child pairs are reserved in evaluation order, preserving the queue tie-break on creation time.
  [[nodiscard]] bst_node_t GetQueueOrder() const { return left_work_id; }
};
static_assert(sizeof(GPUExpandEntry) == 48);
}  // namespace xgboost::tree

#endif  // EXPAND_ENTRY_CUH_
