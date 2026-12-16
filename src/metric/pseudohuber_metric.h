/**
 * Copyright 2026, XGBoost Contributors
 * \file pseudohuber_metric.h
 * \brief Shared declarations for the mean pseudo-Huber error metric.
 */
#ifndef XGBOOST_METRIC_PSEUDOHUBER_METRIC_H_
#define XGBOOST_METRIC_PSEUDOHUBER_METRIC_H_

#include <math.h>  // NOLINT

#include "../common/math.h"      // for Sqr
#include "elementwise_metric.h"  // for elementwise kernels
#include "xgboost/base.h"        // for XGBOOST_DEVICE

namespace xgboost::metric {
struct EvalRowPseudoHuber {
  float slope;

  XGBOOST_DEVICE float operator()(float label, float pred) const {
    double const a = static_cast<double>(label) - pred;
    double const delta = slope;
    double const root = ::sqrt(1.0 + common::Sqr(a / delta));
    if (!::isfinite(root) || !::isfinite(delta)) {
      // Preserve the behavior of the original expression for nonfinite inputs.
      return static_cast<float>(common::Sqr(delta) * (root - 1.0));
    }
    // Rationalize the difference and keep the intermediate squares in float64.
    return static_cast<float>(common::Sqr(a) / (root + 1.0));
  }
};

using PseudoHuberEvalKernel = elementwise::EvalKernel<EvalRowPseudoHuber>;
}  // namespace xgboost::metric

#endif  // XGBOOST_METRIC_PSEUDOHUBER_METRIC_H_
