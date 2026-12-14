/**
 * Copyright 2026, XGBoost Contributors
 * \file absolute_error_obj.cc
 * \brief SYCL implementation of the absolute-error gradient kernel.
 */
#include "../../../src/objective/absolute_error_obj.h"

#include <dmlc/registry.h>

#include <cmath>    // for hypotf
#include <cstddef>  // for size_t

#include "../../../src/common/kernel.h"  // for KernelRegistration
#include "../common/adaptive_scale.h"    // for AdaptiveScaleGradient

namespace xgboost::sycl::obj {
DMLC_REGISTRY_FILE_TAG(absolute_error_kernel_sycl);

namespace {
struct AbsoluteErrorLoss {
  std::size_t LabelId(std::size_t target) const { return target; }

  GradientPair Gradient(float residual, float residual_scale, float weight, std::size_t) const {
    auto norm = hypotf(residual_scale, residual);
    auto curvature = norm > 0.0f ? residual_scale / norm : 1.0f;
    return GradientPair{weight * residual * curvature, weight * curvature};
  }
};

void AbsoluteErrorGradient(Context const* ctx, HostDeviceVector<float> const& preds,
                           MetaInfo const& info, bst_target_t n_targets,
                           xgboost::linalg::Matrix<GradientPair>* out_gpair) {
  sycl::common::AdaptiveScaleGradient(ctx, preds, info, n_targets, AbsoluteErrorLoss{}, out_gpair);
}

auto const kRegisterAbsoluteErrorGradient =
    xgboost::common::KernelRegistration<xgboost::obj::AbsoluteErrorGradientKernel>{
        {DeviceOrd::kSyclDefault, DeviceOrd::kSyclCPU, DeviceOrd::kSyclGPU},
        &xgboost::sycl::obj::AbsoluteErrorGradient};
}  // namespace
}  // namespace xgboost::sycl::obj
