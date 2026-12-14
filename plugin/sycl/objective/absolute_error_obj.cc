/**
 * Copyright 2026, XGBoost Contributors
 * \file absolute_error_obj.cc
 * \brief SYCL implementation of the absolute-error gradient kernel.
 */
#include "../../../src/objective/absolute_error_obj.h"

#include <dmlc/registry.h>

#include <cmath>    // for fabsf, hypotf, sqrtf
#include <cstddef>  // for size_t

#include "../../../src/collective/aggregator.h"        // for GlobalSum
#include "../../../src/collective/communicator-inl.h"  // for IsDistributed
#include "../../../src/common/kernel.h"                // for KernelRegistration
#include "../../../src/common/optional_weight.h"       // for MakeOptionalWeights
#include "../common/linalg_op.h"                       // for ElementWiseKernel
#include "../device_manager.h"                         // for DeviceManager

namespace xgboost::sycl::obj {
DMLC_REGISTRY_FILE_TAG(absolute_error_kernel_sycl);

namespace {
void AbsoluteErrorGradient(Context const* ctx, HostDeviceVector<float> const& preds,
                           MetaInfo const& info, bst_target_t n_targets,
                           xgboost::linalg::Matrix<GradientPair>* out_gpair) {
  auto device = ctx->Device();
  CHECK(device.IsSycl());
  preds.SetDevice(device);
  auto predt = xgboost::linalg::MakeTensorView(ctx, &preds, info.num_row_, n_targets);
  auto labels = info.labels.View(device);
  auto weights = xgboost::common::MakeOptionalWeights(device, info.weights_);

  sycl::DeviceManager device_manager;
  auto* qu = device_manager.GetQueue(device);

  auto n_stats = static_cast<std::size_t>(n_targets) + 1;
  auto scale_stats = xgboost::linalg::Zeros<double>(ctx, n_stats);
  auto stats = scale_stats.View(device);
  if (info.num_row_ != 0) {
    auto* stats_ptr = stats.Values().data();
    for (bst_target_t target{0}; target < n_targets; ++target) {
      qu->submit([&](::sycl::handler& cgh) {
        auto reduction = ::sycl::reduction(stats_ptr + target, ::sycl::plus<>());
        cgh.parallel_for<>(::sycl::range<1>(info.num_row_), reduction,
                           [=](::sycl::id<1> pid, auto& sum) {
                             std::size_t i = pid[0];
                             sum += weights[i] * sqrtf(fabsf(predt(i, target) - labels(i, target)));
                           });
      });
    }
    qu->submit([&](::sycl::handler& cgh) {
      auto reduction = ::sycl::reduction(stats_ptr + n_targets, ::sycl::plus<>());
      cgh.parallel_for<>(::sycl::range<1>(info.num_row_), reduction,
                         [=](::sycl::id<1> pid, auto& sum) { sum += weights[pid[0]]; });
    });
    qu->wait_and_throw();
  }
  if (xgboost::collective::IsDistributed()) {
    // The CPU allreduce can't access device memory; re-fetch the view to sync the result back.
    auto cpu_ctx = ctx->MakeCPU();
    xgboost::collective::SafeColl(xgboost::collective::GlobalSum(&cpu_ctx, scale_stats.HostView()));
    stats = scale_stats.View(device);
  }

  auto scale = stats.Slice(xgboost::linalg::Range(static_cast<bst_target_t>(0), n_targets));
  sycl::linalg::ElementWiseKernel(scale, [=](std::size_t target) mutable {
    auto sum_weight = stats(n_targets);
    if (sum_weight != 0.0) {
      auto root_mean = stats(target) / sum_weight;
      stats(target) = root_mean * root_mean;
    } else {
      stats(target) = 0.0;
    }
  });

  out_gpair->SetDevice(device);
  out_gpair->Reshape(info.num_row_, n_targets);
  auto gpair = out_gpair->View(device);
  sycl::linalg::ElementWiseKernel(gpair, [=](std::size_t i, std::size_t j) mutable {
    auto residual = predt(i, j) - labels(i, j);
    auto residual_scale = static_cast<float>(stats(j));
    auto norm = hypotf(residual_scale, residual);
    auto curvature = norm > 0.0f ? residual_scale / norm : 1.0f;
    auto weight = weights[i];
    gpair(i, j) = GradientPair{weight * residual * curvature, weight * curvature};
  });
}

auto const kRegisterAbsoluteErrorGradient =
    xgboost::common::KernelRegistration<xgboost::obj::AbsoluteErrorGradientKernel>{
        {DeviceOrd::kSyclDefault, DeviceOrd::kSyclCPU, DeviceOrd::kSyclGPU},
        &xgboost::sycl::obj::AbsoluteErrorGradient};
}  // namespace
}  // namespace xgboost::sycl::obj
