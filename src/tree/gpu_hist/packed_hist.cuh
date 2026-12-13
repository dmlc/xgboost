/**
 * Copyright 2026, XGBoost Contributors
 */
#pragma once

#include <algorithm>  // for max
#include <cstdint>    // for int16_t, int32_t, int64_t, uint16_t, uint32_t, uint64_t
#include <limits>     // for numeric_limits
#include <type_traits>

#include "xgboost/base.h"  // for GradientPairInt64, XGBOOST_DEVICE, XGBOOST_DEV_INLINE
#include "xgboost/span.h"

namespace xgboost::tree::packed_hist {

/** @brief LightGBM SetNumBitsInHistogramBin rule, with signed-safe 16-bit bound.
 *
 * LGB uses <65536 for 16-bit; our pack-16 stores signed int16, so we use
 * <32768 to avoid hess/grad truncation when demoting or accumulating.
 */
[[nodiscard]] inline std::uint8_t HistBitsForLeaf(std::uint64_t num_data_in_leaf,
                                                  int num_grad_quant_bins) {
  auto const bins = static_cast<std::uint64_t>(std::max(num_grad_quant_bins, 1));
  constexpr auto kInt32Max = static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max());
  // Packed int32 g/h fields overflow when n * Q > INT32_MAX. Check before
  // multiplying so a huge leaf does not wrap the uint64 product.
  if (num_data_in_leaf > kInt32Max / bins) {
    return 64;
  }
  std::uint64_t max_stat = num_data_in_leaf * bins;
  if (max_stat < 32768ULL) {
    return 16;
  }
  return 32;
}

// Same layout as a packed int64 word. Selects independent field additions for signed Hessians.
enum class SignedBin32 : std::int64_t {};

// The upper half holds the signed gradient, the lower half the Hessian.
template <typename Bin>
using Half = std::conditional_t<sizeof(Bin) == 4, std::int16_t, std::int32_t>;

template <typename Bin>
[[nodiscard]] XGBOOST_DEVICE inline Bin Pack(GradientPairInt64 const& g) {
  using Word = std::make_unsigned_t<Bin>;
  auto grad = static_cast<Word>(g.GetQuantisedGrad());
  auto hess = static_cast<std::make_unsigned_t<Half<Bin>>>(g.GetQuantisedHess());
  return static_cast<Bin>((grad << (sizeof(Half<Bin>) * 8)) | hess);
}

template <typename Bin>
[[nodiscard]] XGBOOST_DEVICE inline GradientPairInt64 Unpack(Bin word) {
  return {static_cast<Half<Bin>>(word >> (sizeof(Half<Bin>) * 8)), static_cast<Half<Bin>>(word)};
}

// Non-owning view used for both split evaluation and cross-width subtraction.
struct HistogramView {
  std::int64_t* words{nullptr};
  std::uint8_t bits{64};

  static HistogramView Expanded(common::Span<GradientPairInt64> hist) {
    return {reinterpret_cast<std::int64_t*>(hist.data()), 64};
  }

  [[nodiscard]] XGBOOST_DEVICE GradientPairInt64 Load(std::size_t i) const {
    if (bits == 64) {
      return reinterpret_cast<GradientPairInt64 const*>(words)[i];
    }
    return bits == 16 ? Unpack(reinterpret_cast<std::int32_t const*>(words)[i]) : Unpack(words[i]);
  }

  XGBOOST_DEVICE void Store(std::size_t i, GradientPairInt64 const& value) const {
    if (bits == 64) {
      reinterpret_cast<GradientPairInt64*>(words)[i] = value;
    } else if (bits == 16) {
      reinterpret_cast<std::int32_t*>(words)[i] = Pack<std::int32_t>(value);
    } else {
      words[i] = Pack<std::int64_t>(value);
    }
  }
};

}  // namespace xgboost::tree::packed_hist
