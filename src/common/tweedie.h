/**
 * Copyright 2027, XGBoost Contributors
 * \file tweedie.h
 * \brief Shared metric naming for the Tweedie objective and metric.
 */
#ifndef XGBOOST_COMMON_TWEEDIE_H_
#define XGBOOST_COMMON_TWEEDIE_H_

#include <algorithm>  // for find
#include <array>      // for array
#include <string>     // for string

#include "charconv.h"  // for NumericLimits, to_chars

namespace xgboost::common {
inline std::string TweedieMetricName(float rho) {
  // The metric name is also its configuration, so the power must round-trip.
  std::array<char, NumericLimits<float>::kToCharsSize> buf;
  auto end = to_chars(buf.data(), buf.data() + buf.size(), rho).ptr;
  // Powers in [1, 2) always have exponent zero. Keep the usual short names.
  return "tweedie-nloglik@" + std::string{buf.data(), std::find(buf.data(), end, 'E')};
}
}  // namespace xgboost::common

#endif  // XGBOOST_COMMON_TWEEDIE_H_
