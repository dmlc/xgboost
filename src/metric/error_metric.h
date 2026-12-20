/**
 * Copyright 2026, XGBoost Contributors
 * \file error_metric.h
 * \brief Shared declarations for the classification error metric.
 */
#ifndef XGBOOST_METRIC_ERROR_METRIC_H_
#define XGBOOST_METRIC_ERROR_METRIC_H_

#include <cstdio>  // for snprintf, sscanf
#include <limits>  // for numeric_limits

#include "elementwise_metric.h"  // for elementwise kernels
#include "xgboost/base.h"        // for bst_float

namespace xgboost::metric {
struct EvalError {
  explicit EvalError(const char* param) {
    if (param != nullptr) {
      CHECK_EQ(sscanf(param, "%f", &threshold_), 1)
          << "unable to parse the threshold value for the error metric";
      has_param_ = true;
    } else {
      threshold_ = 0.5f;
      has_param_ = false;
    }
  }
  [[nodiscard]] const char* Name() const {
    if (!has_param_ || threshold_ == 0.5f) {
      return "error";
    }
    // The metric name is also its saved configuration. Keep the usual six significant
    // digits when possible, but add enough digits to recover the threshold exactly.
    static thread_local char name[32];
    constexpr auto kMaxDigits = std::numeric_limits<bst_float>::max_digits10;
    for (int digits = 6; digits <= kMaxDigits; ++digits) {
      std::snprintf(name, sizeof(name), "error@%.*g", digits, threshold_);
      bst_float parsed;
      if (std::sscanf(name, "error@%f", &parsed) == 1 && parsed == threshold_) {
        break;
      }
    }
    return name;
  }

  [[nodiscard]] XGBOOST_DEVICE bst_float operator()(bst_float label, bst_float pred) const {
    // assume label is in [0,1]
    return pred > threshold_ ? 1.0f - label : label;
  }

  static double GetFinal(double esum, double wsum) { return wsum == 0 ? esum : esum / wsum; }

 private:
  bst_float threshold_;
  bool has_param_;
};

using ErrorEvalKernel = elementwise::EvalKernel<EvalError>;
}  // namespace xgboost::metric

#endif  // XGBOOST_METRIC_ERROR_METRIC_H_
