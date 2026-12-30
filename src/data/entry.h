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
 * The user-provided `missing` applies only to numeric columns. Dataframes have their own
 * representation of missing categories, which the adapters convert to NaN. The codes of
 * a categorical column are never compared with `missing`.
 */
struct IsValidFunctor {
  float missing;
  // Segment pointer for the categories in each column. A numeric column has an empty
  // segment. Empty if the input doesn't carry type information, like a numpy array.
  common::Span<std::int32_t const> cat_segments;

  XGBOOST_DEVICE explicit IsValidFunctor(float missing) : missing(missing) {}
  XGBOOST_DEVICE IsValidFunctor(float missing, common::Span<std::int32_t const> cat_segments)
      : missing(missing), cat_segments{cat_segments} {}

  [[nodiscard]] XGBOOST_DEVICE bool IsCat(bst_idx_t fidx) const {
    return !cat_segments.empty() && cat_segments.data()[fidx] != cat_segments.data()[fidx + 1];
  }

  XGBOOST_DEVICE bool operator()(float value) const {
    return !(common::CheckNAN(value) || value == missing);
  }

  XGBOOST_DEVICE bool operator()(const data::COOTuple& e) const {
    return (*this)(e.value) || (!common::CheckNAN(e.value) && this->IsCat(e.column_idx));
  }

  XGBOOST_DEVICE bool operator()(const Entry& e) const {
    return (*this)(e.fvalue) || (!common::CheckNAN(e.fvalue) && this->IsCat(e.index));
  }
};

/**
 * @brief Create the functor for a batch of input data.
 */
template <typename AdapterBatchT>
[[nodiscard]] XGBOOST_DEVICE IsValidFunctor MakeIsValid(AdapterBatchT const& batch, float missing) {
  return IsValidFunctor{missing, batch.CatSegments()};
}
}  // namespace xgboost::data
