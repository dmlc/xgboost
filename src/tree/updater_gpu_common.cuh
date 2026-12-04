/**
 * Copyright 2017-2026, XGBoost contributors
 */
#pragma once
#include <cstdint>  // for uint32_t
#include <limits>   // for numeric_limits

#include "../data/batch_utils.h"  // for DftPrefetchBatches, StaticBatch
#include "param.h"                // for TrainParam
#include "xgboost/base.h"         // for bst_bin_t, GradientPairInt64
#include "xgboost/span.h"         // for Span
#include "xgboost/task.h"         // for ObjInfo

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

  [[nodiscard]] XGBOOST_DEV_INLINE bool Update(float new_loss_chg, bst_bin_t bin,
                                               DefaultDirection dir, SplitKind kind) {
    if (new_loss_chg > this->loss_chg) {
      this->loss_chg = new_loss_chg;
      this->bin = bin;
      this->dir = dir;
      this->kind = kind;
      return true;
    }
    return false;
  }

  [[nodiscard]] XGBOOST_DEVICE bool IsCategorical() const { return kind != SplitKind::kNumerical; }
};
static_assert(sizeof(DeviceSplitCandidate) == 16);

struct MultiSplitCandidate {
  float loss_chg{-std::numeric_limits<float>::max()};
  DefaultDirection dir{kLeftDir};
  int findex{-1};
  float fvalue{0};
  // categorical split, either it's the split category for OHE or the threshold for partition-based
  // split.
  bst_cat_t thresh{-1};

  bool is_cat{false};

  common::Span<GradientPairInt64 const> child_sum;

  MultiSplitCandidate() = default;

  XGBOOST_DEVICE void Update(float loss_chg_in, DefaultDirection dir_in, float fvalue_in,
                             int findex_in, common::Span<GradientPairInt64 const> node_sum_in,
                             bool cat) {
    if (loss_chg_in > loss_chg) {
      loss_chg = loss_chg_in;
      dir = dir_in;
      fvalue = fvalue_in;
      is_cat = cat;
      child_sum = node_sum_in;
      findex = findex_in;
    }
  }

  /**
   * @brief Update for partition-based splits.
   */
  XGBOOST_DEVICE void UpdateCat(float loss_chg_in, DefaultDirection dir_in, bst_cat_t thresh_in,
                                bst_feature_t findex_in,
                                common::Span<GradientPairInt64 const> node_sum_in) {
    if (loss_chg_in > loss_chg) {
      loss_chg = loss_chg_in;
      dir = dir_in;
      fvalue = std::numeric_limits<float>::quiet_NaN();
      thresh = thresh_in;
      is_cat = true;
      child_sum = node_sum_in;
      findex = findex_in;
    }
  }
};

namespace cuda_impl {
inline BatchParam HistBatch(TrainParam const& param) {
  auto p = BatchParam{param.max_bin, TrainParam::DftSparseThreshold()};
  p.prefetch_copy = true;
  p.n_prefetch_batches = ::xgboost::cuda_impl::DftPrefetchBatches();
  return p;
}

inline BatchParam ApproxBatch(TrainParam const& p, common::Span<float const> hess,
                              ObjInfo const& task) {
  auto batch = BatchParam{p.max_bin, hess, !task.const_hess};
  batch.prefetch_copy = true;
  batch.n_prefetch_batches = ::xgboost::cuda_impl::DftPrefetchBatches();
  return batch;
}
}  // namespace cuda_impl

template <typename T>
struct SumCallbackOp {
  // Running prefix
  T running_total{T{}};

  SumCallbackOp() = default;
  XGBOOST_DEVICE T operator()(T block_aggregate) {
    T old_prefix = running_total;
    running_total += block_aggregate;
    return old_prefix;
  }
};
}  // namespace xgboost::tree
