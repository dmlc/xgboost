/**
 * Copyright 2026, XGBoost Contributors
 * \file quantile_obj.cc
 * \brief SYCL implementation of the quantile objective kernels.
 */
#include "../../../src/objective/quantile_obj.h"

#include <dmlc/registry.h>

#include <cmath>    // for fmaxf, tanhf
#include <cstddef>  // for size_t

#include "../../../src/common/kernel.h"  // for KernelRegistration
#include "../common/adaptive_scale.h"    // for AdaptiveScaleGradient
#include "../device_manager.h"           // for DeviceManager

namespace xgboost::sycl::obj {
DMLC_REGISTRY_FILE_TAG(quantile_kernel_sycl);

namespace {
constexpr float kSmoothingScale{0.04f};
constexpr float kMinSurrogateRatio{3.0e-4f};

struct QuantileLoss {
  xgboost::common::Span<float const> alpha;

  // Every alpha is predicted from the same label column.
  std::size_t LabelId(std::size_t) const { return 0; }

  GradientPair Gradient(float residual, float residual_scale, float weight,
                        std::size_t target) const {
    if (!(residual_scale > 0.0f) || weight == 0.0f) {
      return GradientPair{0.0f, 0.0f};
    }
    auto x = residual / (kSmoothingScale * residual_scale);
    auto tanh_x = tanhf(x);
    auto ratio = x == 0.0f ? 1.0f : tanh_x / x;
    ratio = fmaxf(ratio, kMinSurrogateRatio);
    auto grad = 0.5f * residual_scale * (tanh_x + 1.0f - 2.0f * alpha[target]);
    auto hess = 0.5f / kSmoothingScale * ratio;
    return GradientPair{weight * grad, weight * hess};
  }
};

void QuantileGradient(Context const* ctx, HostDeviceVector<float> const& preds,
                      MetaInfo const& info, bst_target_t n_targets,
                      HostDeviceVector<float> const& alpha,
                      xgboost::linalg::Matrix<GradientPair>* out_gpair) {
  alpha.SetDevice(ctx->Device());
  sycl::common::AdaptiveScaleGradient(ctx, preds, info, n_targets,
                                      QuantileLoss{alpha.ConstDeviceSpan()}, out_gpair);
}

void QuantileTransform(Context const* ctx, HostDeviceVector<float>* predictions,
                       std::size_t n_alphas) {
  auto device = ctx->Device();
  CHECK(device.IsSycl());
  predictions->SetDevice(device);
  auto* values = predictions->DevicePointer();
  auto n_rows = predictions->Size() / n_alphas;

  sycl::DeviceManager device_manager;
  auto* qu = device_manager.GetQueue(device);
  qu->submit([&](::sycl::handler& cgh) {
      cgh.parallel_for<>(::sycl::range<1>(n_rows), [=](::sycl::id<1> pid) {
        auto* point = values + pid[0] * n_alphas;
        for (std::size_t i{1}; i < n_alphas; ++i) {
          auto value = point[i];
          auto pos = i;
          while (pos > 0 && point[pos - 1] > value) {
            point[pos] = point[pos - 1];
            --pos;
          }
          point[pos] = value;
        }
      });
    }).wait_and_throw();
}

auto const kRegisterQuantileGradient =
    xgboost::common::KernelRegistration<xgboost::obj::QuantileGradientKernel>{
        {DeviceOrd::kSyclDefault, DeviceOrd::kSyclCPU, DeviceOrd::kSyclGPU},
        &xgboost::sycl::obj::QuantileGradient};
auto const kRegisterQuantileTransform =
    xgboost::common::KernelRegistration<xgboost::obj::QuantileTransformKernel>{
        {DeviceOrd::kSyclDefault, DeviceOrd::kSyclCPU, DeviceOrd::kSyclGPU},
        &xgboost::sycl::obj::QuantileTransform};
}  // namespace
}  // namespace xgboost::sycl::obj
