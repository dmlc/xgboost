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

}  // namespace xgboost::tree
