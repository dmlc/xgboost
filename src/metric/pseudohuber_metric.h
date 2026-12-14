/**
 * Copyright 2026, XGBoost Contributors
 * \file pseudohuber_metric.h
 * \brief Shared declarations for the mean pseudo-Huber error metric.
 */
#ifndef XGBOOST_METRIC_PSEUDOHUBER_METRIC_H_
#define XGBOOST_METRIC_PSEUDOHUBER_METRIC_H_

#include <cmath>  // for isfinite, sqrt

#include "../common/math.h"      // for Sqr
#include "elementwise_metric.h"  // for elementwise kernels
#include "xgboost/base.h"        // for bst_float

namespace xgboost::metric {
struct EvalRowPseudoHuber {
  float slope;

  XGBOOST_DEVICE bst_float operator()(bst_float label, bst_float pred) const {
    double const a = static_cast<double>(label) - pred;
    double const delta = slope;
    double const root = std::sqrt(1.0 + common::Sqr(a / delta));
    if (!std::isfinite(root) || !std::isfinite(delta)) {
      // Preserve the behavior of the original expression for nonfinite inputs.
      return static_cast<bst_float>(common::Sqr(delta) * (root - 1.0));
    }
    // Rationalize the difference and keep the intermediate squares in float64.
    return static_cast<bst_float>(common::Sqr(a) / (root + 1.0));
  }
};

using PseudoHuberEvalKernel = elementwise::EvalKernel<EvalRowPseudoHuber>;
}  // namespace xgboost::metric

#endif  // XGBOOST_METRIC_PSEUDOHUBER_METRIC_H_
