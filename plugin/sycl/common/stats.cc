/*!
 * Copyright by Contributors 2017-2026
 */

#include "../../../src/common/stats.h"

#include <cstddef>  // for size_t
#include <cstdint>  // for int64_t
#include <sycl/sycl.hpp>

#include "../../../src/collective/aggregator.h"        // for GlobalSum
#include "../../../src/collective/communicator-inl.h"  // for IsDistributed
#include "../../../src/common/optional_weight.h"       // for SumOptionalWeights
#include "../device_manager.h"
#include "linalg_op.h"  // for ElementWiseKernel

namespace xgboost::common::sycl_impl {
namespace {
// out(j) = sum_i fn(i, j) over all workers, accumulated in double on the device.
template <typename Fn>
void ColumnSum(Context const* ctx, std::size_t n_rows, std::size_t n_cols, Fn fn,
               linalg::VectorView<float> out) {
  auto device = ctx->Device();
  auto sums = linalg::Zeros<double>(ctx, out.Size());
  auto d_sums = sums.View(device);
  if (n_rows != 0) {
    sycl::DeviceManager device_manager;
    auto* qu = device_manager.GetQueue(device);
    auto* sums_ptr = d_sums.Values().data();
    for (std::size_t j = 0; j < n_cols; ++j) {
      qu->submit([&](::sycl::handler& cgh) {
        auto reduction = ::sycl::reduction(sums_ptr + j, ::sycl::plus<>());
        cgh.parallel_for<>(::sycl::range<1>(n_rows), reduction,
                           [=](::sycl::id<1> pid, auto& sum) { sum += fn(pid[0], j); });
      });
    }
    qu->wait_and_throw();
  }
  if (collective::IsDistributed()) {
    // The CPU allreduce can't access device memory; re-fetch the view to sync the result back.
    auto cpu_ctx = ctx->MakeCPU();
    SafeColl(collective::GlobalSum(&cpu_ctx, sums.HostView()));
    d_sums = sums.View(device);
  }
  xgboost::sycl::linalg::ElementWiseKernel(
      out, [=](std::size_t j) mutable { out(j) = static_cast<float>(d_sums(j)); });
}
}  // namespace

void Mean(Context const* ctx, linalg::VectorView<float const> v, linalg::VectorView<float> out) {
  sycl::DeviceManager device_manager;
  auto* qu = device_manager.GetQueue(ctx->Device());

  float n = v.Size();
  qu->submit([&](::sycl::handler& cgh) {
      auto reduction = ::sycl::reduction(&(out(0)), 0.0f, ::sycl::plus<float>(),
                                         ::sycl::property::reduction::initialize_to_identity());
      cgh.parallel_for<>(::sycl::range<1>(v.Size()), reduction, [=](::sycl::id<1> pid, auto& sum) {
        size_t i = pid[0];
        sum += v(i) / n;
      });
    }).wait_and_throw();
}

void SampleMean(Context const* ctx, linalg::MatrixView<float const> v,
                linalg::VectorView<float> out) {
  // ColumnSum divides by the global row count, so it is reduced across workers first.
  std::int64_t n_samples = v.Shape(0);
  auto cpu_ctx = ctx->MakeCPU();
  SafeColl(collective::GlobalSum(&cpu_ctx, linalg::MakeVec(&n_samples, 1)));
  auto n_rows_f64 = static_cast<double>(n_samples);
  ColumnSum(
      ctx, v.Shape(0), v.Shape(1),
      [=](std::size_t i, std::size_t j) { return v(i, j) / n_rows_f64; }, out);
}

void WeightedSampleMean(Context const* ctx, linalg::MatrixView<float const> v,
                        common::Span<float const> w, linalg::VectorView<float> out) {
  // ColumnSum divides by the global sum of weights, so it is reduced across workers first.
  auto sum_w = SumOptionalWeights(ctx, OptionalWeights{w}, v.Shape(0));
  auto cpu_ctx = ctx->MakeCPU();
  SafeColl(collective::GlobalSum(&cpu_ctx, linalg::MakeVec(&sum_w, 1)));
  CHECK_GT(sum_w, 0.0) << "weights must contain at least one non-zero value.";
  ColumnSum(
      ctx, v.Shape(0), v.Shape(1),
      [=](std::size_t i, std::size_t j) { return v(i, j) / sum_w * w[i]; }, out);
}
}  // namespace xgboost::common::sycl_impl
