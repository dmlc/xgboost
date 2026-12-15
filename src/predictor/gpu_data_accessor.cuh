/**
 * Copyright 2017-2026, XGBoost Contributors
 */
#pragma once

#include <cmath>
#include <limits>
#include <type_traits>
#include <utility>

#include "../common/categorical.h"  // for IsCat
#include "xgboost/context.h"        // for Context
#include "xgboost/data.h"           // for Entry, SparsePage
#include "xgboost/span.h"           // for Span

namespace xgboost::predictor {
struct SparsePageView {
  common::Span<const Entry> d_data;
  common::Span<const bst_idx_t> d_row_ptr;
  bst_feature_t num_features;

  SparsePageView() = default;
  explicit SparsePageView(Context const* ctx, SparsePage const& page, bst_feature_t n_features)
      : d_data{[&] {
          page.data.SetDevice(ctx->Device());
          return page.data.ConstDeviceSpan();
        }()},
        d_row_ptr{[&] {
          page.offset.SetDevice(ctx->Device());
          return page.offset.ConstDeviceSpan();
        }()},
        num_features{n_features} {}

  /**
   * @brief Value of feature `fidx` in row `ridx`, NaN if missing. Entries in a row are sorted by
   *        feature index. A row can repeat a feature, in which case the last entry wins, the
   *        same as the CPU feature vector.
   */
  [[nodiscard]] __device__ float GetElement(size_t ridx, size_t fidx) const {
    auto const* first = d_data.data() + d_row_ptr[ridx];
    auto const* last = d_data.data() + d_row_ptr[ridx + 1];
    auto const n = static_cast<std::size_t>(last - first);
    if (n == this->NumCols() && fidx < n) {
      // Dense row shortcut. The count alone is not enough when a row holds duplicates, so
      // check that the slot holds this feature and that the next slot doesn't repeat it.
      auto const* e = first + fidx;
      if (e->index == fidx && (fidx + 1 == n || (e + 1)->index != fidx)) {
        return e->fvalue;
      }
    }
    // Upper bound on the feature index, then step back to the last match.
    auto const* lo = first;
    auto const* hi = last;
    while (lo < hi) {
      auto const* mid = lo + (hi - lo) / 2;
      if (mid->index <= fidx) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    if (lo != first && (lo - 1)->index == fidx) {
      return (lo - 1)->fvalue;
    }
    return std::numeric_limits<float>::quiet_NaN();
  }

  [[nodiscard]] XGBOOST_DEVICE size_t NumRows() const { return d_row_ptr.size() - 1; }
  [[nodiscard]] XGBOOST_DEVICE size_t NumCols() const { return num_features; }
};

template <typename EncAccessor>
struct SparsePageLoaderNoShared {
 public:
  using SupportShmemLoad = std::false_type;

  SparsePageView data;
  EncAccessor acc;

  template <typename Fidx>
  [[nodiscard]] __device__ float GetElement(bst_idx_t ridx, Fidx fidx) const {
    return acc(data.GetElement(ridx, fidx), fidx);
  }
  [[nodiscard]] XGBOOST_DEVICE bst_idx_t NumRows() const { return data.NumRows(); }
  [[nodiscard]] XGBOOST_DEVICE bst_idx_t NumCols() const { return data.NumCols(); }
};

template <typename Accessor, typename EncAccessor>
struct EllpackLoader {
 public:
  using SupportShmemLoad = std::false_type;

  Accessor matrix;
  EncAccessor acc;

  XGBOOST_DEVICE EllpackLoader(Accessor m, bool /*use_shared*/, bst_feature_t /*n_features*/,
                               bst_idx_t /*n_samples*/, float /*missing*/, EncAccessor&& acc)
      : matrix{std::move(m)}, acc{std::forward<EncAccessor>(acc)} {}

  [[nodiscard]] XGBOOST_DEV_INLINE float GetElement(size_t ridx, size_t fidx) const {
    auto gidx = matrix.template GetBinIndex<false>(ridx, fidx);
    if (gidx == -1) {
      return std::numeric_limits<float>::quiet_NaN();
    }
    if (common::IsCat(matrix.feature_types, fidx)) {
      return this->acc(matrix.gidx_fvalue_map[gidx], fidx);
    }
    if (gidx == static_cast<bst_bin_t>(matrix.feature_segments[fidx])) {
      return -std::numeric_limits<float>::infinity();
    }
    return matrix.gidx_fvalue_map[gidx - 1];
  }

  [[nodiscard]] XGBOOST_DEVICE bst_idx_t NumCols() const { return this->matrix.NumFeatures(); }
  [[nodiscard]] XGBOOST_DEVICE bst_idx_t NumRows() const { return this->matrix.n_rows; }
};
}  // namespace xgboost::predictor
