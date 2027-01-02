/**
 * Copyright 2026, XGBoost Contributors
 * \file fit_stump.cc
 * \brief SYCL implementation of the base_score estimation from gradients.
 */
#include "../../../src/tree/fit_stump.h"

#include <cstddef>  // for size_t
#include <sycl/sycl.hpp>

#include "../../../src/collective/aggregator.h"        // for GlobalSum
#include "../../../src/collective/communicator-inl.h"  // for IsDistributed
#include "../common/linalg_op.h"                       // for ElementWiseKernel
#include "../device_manager.h"                         // for DeviceManager

namespace xgboost::tree::sycl_impl {
void FitStump(Context const* ctx, linalg::TensorView<GradientPair const, 2> gpair,
              linalg::VectorView<float> out) {
  auto device = ctx->Device();
  auto n_samples = gpair.Shape(0);
  auto n_targets = out.Size();
  CHECK_EQ(n_targets, gpair.Shape(1));

  // Gradient and hessian sums for each target, interleaved.
  auto sum = linalg::Zeros<double>(ctx, n_targets * 2);
  auto d_sum = sum.View(device);
  if (n_samples != 0) {
    sycl::DeviceManager device_manager;
    auto* qu = device_manager.GetQueue(device);
    auto* sum_ptr = d_sum.Values().data();
    for (std::size_t t = 0; t < n_targets; ++t) {
      qu->submit([&](::sycl::handler& cgh) {
        auto grad_reduction = ::sycl::reduction(sum_ptr + 2 * t, ::sycl::plus<>());
        auto hess_reduction = ::sycl::reduction(sum_ptr + 2 * t + 1, ::sycl::plus<>());
        cgh.parallel_for<>(::sycl::range<1>(n_samples), grad_reduction, hess_reduction,
                           [=](::sycl::id<1> pid, auto& grad, auto& hess) {
                             auto g = gpair(pid[0], t);
                             grad += g.GetGrad();
                             hess += g.GetHess();
                           });
      });
    }
    qu->wait_and_throw();
  }
  if (collective::IsDistributed()) {
    // The CPU allreduce can't access device memory; re-fetch the view to sync the result back.
    auto cpu_ctx = ctx->MakeCPU();
    SafeColl(collective::GlobalSum(&cpu_ctx, sum.HostView()));
    d_sum = sum.View(device);
  }

  xgboost::sycl::linalg::ElementWiseKernel(out, [=](std::size_t t) mutable {
    out(t) = static_cast<float>(CalcUnregularizedWeight(d_sum(2 * t), d_sum(2 * t + 1)));
  });
}
}  // namespace xgboost::tree::sycl_impl
