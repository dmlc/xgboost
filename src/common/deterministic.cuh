/**
 * Copyright 2020-2026, XGBoost Contributors
 */
#ifndef XGBOOST_COMMON_DETERMINISTIC_CUH_
#define XGBOOST_COMMON_DETERMINISTIC_CUH_

#include <cmath>    // for frexp, ldexp
#include <cstdint>  // for int64_t
#include <limits>   // for numeric_limits

#include "xgboost/base.h"  // XGBOOST_DEVICE

namespace xgboost::common {
// Following 2 functions are slightly modified version of fbcuda.

/**
 * \brief Constructs a rounding factor used to truncate elements in a sum such that the
 *        sum of the truncated elements is the same no matter what the order of the sum
 *        is.
 *
 * Algorithm 5: Reproducible Sequential Sum in 'Fast Reproducible Floating-Point
 * Summation' by Demmel and Nguyen.
 */
template <typename T>
XGBOOST_DEVICE T CreateRoundingFactor(T max_abs, bst_idx_t n) {
  T delta = max_abs / (static_cast<T>(1.0) -
                       static_cast<T>(2.0) * static_cast<T>(n) * std::numeric_limits<T>::epsilon());

  // Calculate ceil(log_2(delta)).
  // frexpf() calculates exp and returns `x` such that
  // delta = x * 2^exp, where `x` in (-1.0, -0.5] U [0.5, 1).
  // Because |x| < 1, exp is exactly ceil(log_2(delta)).
  int exp;
  std::frexp(delta, &exp);

  // return M = 2 ^ ceil(log_2(delta))
  return std::ldexp(static_cast<T>(1.0), exp);
}

template <typename T>
XGBOOST_DEVICE T TruncateWithRounding(T const rounding_factor, T const x) {
  return (rounding_factor + x) - rounding_factor;
}

XGBOOST_DEVICE inline std::int64_t PreservePositiveMass(double value, std::int64_t quantized) {
  return (value > 0.0 && quantized == 0) ? std::int64_t{1} : quantized;
}

// Scale a sum of non-negative values to fit in a signed 64-bit accumulator.
struct FloatQuantiser {
  double to_fixed_point;
  double to_floating_point;
  XGBOOST_DEVICE FloatQuantiser(double max_abs, bst_idx_t n) {
    auto rounding = CreateRoundingFactor(max_abs, n);
    // Reserve a sign bit and one bit of headroom for rounding.
    constexpr std::int64_t kMaxInt = std::int64_t{1} << 62;
    to_floating_point = rounding / static_cast<double>(kMaxInt);
    to_fixed_point = 1.0 / to_floating_point;
  }

  [[nodiscard]] XGBOOST_DEVICE std::int64_t ToFixedPoint(double val) const {
    return static_cast<std::int64_t>(val * to_fixed_point);
  }
  [[nodiscard]] XGBOOST_DEVICE double ToFloatingPoint(std::int64_t val) const {
    return static_cast<double>(val) * to_floating_point;
  }
};
}  // namespace xgboost::common
#endif  // XGBOOST_COMMON_DETERMINISTIC_CUH_
