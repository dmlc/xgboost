/**
 *  Copyright 2019-2025, XGBoost Contributors
 */
#pragma once

#include <cstdint>  // for int32_t

#include "../common/math.h"  // for CheckNAN
#include "xgboost/base.h"    // for bst_idx_t
#include "xgboost/data.h"    // for Entry
#include "xgboost/span.h"    // for Span

namespace xgboost::data {
struct COOTuple {
  COOTuple() = default;
  XGBOOST_DEVICE COOTuple(bst_idx_t row_idx, bst_idx_t column_idx, float value)
      : row_idx(row_idx), column_idx(column_idx), value(value) {}

  bst_idx_t row_idx{0};
  bst_idx_t column_idx{0};
  float value{0};
};

/**
 * @brief Check whether an input element is valid (not missing).
 *
 * Dataframe adapters represent missing categories as NaN. A user-provided `missing`
 * can be a valid category code, so it only applies to columns without a dictionary.
 */
struct IsValidFunctor {
  float missing;
  // Category offsets per column. Empty for inputs without dictionary metadata.
  common::Span<std::int32_t const> cat_segments;

  XGBOOST_DEVICE explicit IsValidFunctor(float missing,
                                         common::Span<std::int32_t const> segments = {})
      : missing{missing}, cat_segments{segments} {}

  [[nodiscard]] XGBOOST_DEVICE bool IsCat(bst_idx_t fidx) const {
    // CheckNonEmptyCategory rejects empty dictionaries, so only numeric columns have
    // an empty segment.
    return !cat_segments.empty() && cat_segments[fidx] != cat_segments[fidx + 1];
  }

  XGBOOST_DEVICE bool operator()(float value, bst_idx_t fidx) const {
    return !common::CheckNAN(value) && (value != missing || this->IsCat(fidx));
  }

  XGBOOST_DEVICE bool operator()(const data::COOTuple& e) const {
    return (*this)(e.value, e.column_idx);
  }

  XGBOOST_DEVICE bool operator()(const Entry& e) const { return (*this)(e.fvalue, e.index); }
};

/**
 * @brief Create the functor for a batch of input data.
 */
template <typename AdapterBatchT>
[[nodiscard]] XGBOOST_DEVICE IsValidFunctor MakeIsValid(AdapterBatchT const& batch, float missing) {
  return IsValidFunctor{missing, batch.CatSegments()};
}
}  // namespace xgboost::data
