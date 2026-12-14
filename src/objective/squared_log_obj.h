/**
 * Copyright 2026, XGBoost Contributors
 * \file squared_log_obj.h
 * \brief Shared declarations for the squared-log objective.
 */
#ifndef XGBOOST_OBJECTIVE_SQUARED_LOG_OBJ_H_
#define XGBOOST_OBJECTIVE_SQUARED_LOG_OBJ_H_

#include <algorithm>  // for clamp
#include <cmath>      // for expm1, fmaxf, log1p, nextafter, pow
#include <limits>     // for numeric_limits

#include "elementwise_objective.h"  // for elementwise kernels
#include "xgboost/base.h"           // for GradientPair

namespace xgboost::obj {
struct SquaredLogError {
  XGBOOST_DEVICE static bool CheckLabel(float label) { return label > -1.0f; }
  XGBOOST_DEVICE static float FirstOrderGradient(float predt, float label) {
    predt = fmaxf(predt, -1.0f + 1e-6f);
    return (std::log1p(predt) - std::log1p(label)) / (predt + 1.0f);
  }
  XGBOOST_DEVICE static float SecondOrderGradient(float predt, float label) {
    predt = fmaxf(predt, -1.0f + 1e-6f);
    auto hess = (-std::log1p(predt) + std::log1p(label) + 1.0f) / std::pow(predt + 1.0f, 2.0f);
    return fmaxf(hess, 1e-6f);
  }
  static char const* LabelErrorMsg() {
    return "label must be greater than -1 for rmsle so that log(label + 1) can be valid.";
  }
};

struct SquaredLogGradient {
  XGBOOST_DEVICE GradientPair operator()(float predt, float label, float weight) const {
    auto grad = SquaredLogError::FirstOrderGradient(predt, label);
    auto hess = SquaredLogError::SecondOrderGradient(predt, label);
    return {grad * weight, hess * weight};
  }
};

struct SquaredLog1pGradient {
  XGBOOST_DEVICE GradientPair operator()(float predt, float label, float weight) const {
    return {(predt - std::log1p(label)) * weight, weight};
  }
};

struct SquaredLogLabelCheck {
  XGBOOST_DEVICE bool operator()(float value) const { return SquaredLogError::CheckLabel(value); }
};

struct SquaredLog1pTransform {
  XGBOOST_DEVICE float operator()(float value) const { return std::log1p(value); }
};

struct SquaredLog1pPredTransform {
  XGBOOST_DEVICE float operator()(float margin) const {
    // expm1 can round to -1 or overflow, both of which invalidate RMSLE.
    return std::clamp(std::expm1(margin), std::nextafter(-1.0f, 0.0f),
                      std::numeric_limits<float>::max());
  }
};

using SquaredLog1pTransformKernel = elementwise::TransformKernel<SquaredLog1pTransform>;
using SquaredLog1pPredTransformKernel = elementwise::TransformKernel<SquaredLog1pPredTransform>;
using SquaredLogGradientKernel = elementwise::GradientKernel<SquaredLogGradient>;
using SquaredLog1pGradientKernel = elementwise::GradientKernel<SquaredLog1pGradient>;
using SquaredLogValidationKernel = elementwise::ValidationKernel<SquaredLogLabelCheck>;
}  // namespace xgboost::obj

#endif  // XGBOOST_OBJECTIVE_SQUARED_LOG_OBJ_H_
