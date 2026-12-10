/**
 * Copyright 2020-2026, XGBoost Contributors
 */
#ifndef EXPAND_ENTRY_CUH_
#define EXPAND_ENTRY_CUH_

#include <cstdint>  // for uint32_t
#include <limits>   // for numeric_limits

#include "xgboost/base.h"  // for bst_bin_t, bst_node_t

namespace xgboost::tree {
/**
 * @brief Default direction to be followed in case of missing values
 */
enum DefaultDirection {
  /** move to left child */
  kLeftDir = 0,
  /** move to right child */
  kRightDir
};

enum class SplitKind : std::uint32_t { kNumerical, kOneHot, kPartition };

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
static_assert(sizeof(DeviceSplitCandidate) == 16);

/**
 * @brief Split entry for both scalar and vector leaves. Node weights and gradient sums are
 *        stored in the evaluator, indexed by the node ID.
 */
struct GPUExpandEntry {
  bst_node_t nidx{0};
  bst_node_t depth{0};
  DeviceSplitCandidate split{};
  // Sum of hessians across all targets for the left and right children.
  double left_hess{0};
  double right_hess{0};
  int findex{-1};
  // Cut value for numerical splits, NaN for categorical splits.
  float fvalue{0};
  bst_node_t left_nidx{-1};

  [[nodiscard]] float GetLossChange() const { return split.loss_chg; }
  [[nodiscard]] bst_node_t GetNodeId() const { return nidx; }

  // During tree growth, RegTree allocates sibling nodes consecutively.
  [[nodiscard]] bst_node_t RightChild() const { return left_nidx + 1; }
};
}  // namespace xgboost::tree

#endif  // EXPAND_ENTRY_CUH_
