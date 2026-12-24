/**
 * Copyright 2026, XGBoost Contributors
 * \file error_metric.h
 * \brief Shared declarations for the classification error metric.
 */
#ifndef XGBOOST_METRIC_ERROR_METRIC_H_
#define XGBOOST_METRIC_ERROR_METRIC_H_

#include <limits>   // for numeric_limits
#include <locale>   // for locale
#include <sstream>  // for istringstream, ostringstream
#include <string>   // for string

#include "elementwise_metric.h"  // for elementwise kernels
#include "xgboost/base.h"        // for bst_float

namespace xgboost::metric {
struct EvalError {
  explicit EvalError(const char* param) {
    if (param != nullptr) {
      CHECK(ParseThreshold(param, &threshold_))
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
    static thread_local std::string name;
    constexpr auto kMaxDigits = std::numeric_limits<bst_float>::max_digits10;
    for (int digits = 6; digits <= kMaxDigits; ++digits) {
      std::ostringstream out;
      out.imbue(std::locale::classic());
      out.precision(digits);
      out << threshold_;
      auto value = out.str();
      bst_float parsed;
      if (digits == kMaxDigits || (ParseThreshold(value, &parsed) && parsed == threshold_)) {
        name = "error@" + value;
        break;
      }
    }
    return name.c_str();
  }

  [[nodiscard]] XGBOOST_DEVICE bst_float operator()(bst_float label, bst_float pred) const {
    // assume label is in [0,1]
    return pred > threshold_ ? 1.0f - label : label;
  }

  static double GetFinal(double esum, double wsum) { return wsum == 0 ? esum : esum / wsum; }

 private:
  static bool ParseThreshold(std::string value, bst_float* threshold) {
    // Preserve the optional float suffix accepted by error@0.5f.
    if (!value.empty() && (value.back() == 'f' || value.back() == 'F')) {
      value.pop_back();
    }
    std::istringstream in{value};
    in.imbue(std::locale::classic());
    if (in >> *threshold) {
      return in.eof();
    }
    // libc++ sets failbit for representable subnormal floats. Retry those
    // values at double precision without changing normal float rounding.
    in.clear();
    in.seekg(0);
    double parsed;
    constexpr auto kMin = std::numeric_limits<bst_float>::min();
    if (!(in >> parsed) || !in.eof() || !(parsed > -kMin && parsed < kMin)) {
      return false;
    }
    *threshold = static_cast<bst_float>(parsed);
    return *threshold != 0.0f;
  }

  bst_float threshold_;
  bool has_param_;
};

using ErrorEvalKernel = elementwise::EvalKernel<EvalError>;
}  // namespace xgboost::metric

#endif  // XGBOOST_METRIC_ERROR_METRIC_H_
