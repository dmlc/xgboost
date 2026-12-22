/**
 * Copyright 2022-2026, XGBoost Contributors
 */
#include "stats.h"

#include <algorithm>  // std::max
#include <cstddef>    // std::size_t
#include <cstdint>    // std::int64_t
#include <numeric>    // std::accumulate

#include "../collective/aggregator.h"    // for GlobalSum
#include "numeric.h"                     // for TransformReduce
#include "xgboost/context.h"             // Context
#include "xgboost/host_device_vector.h"  // HostDeviceVector
#include "xgboost/linalg.h"              // Matrix, Vector, Zeros
#include "xgboost/logging.h"             // CHECK_EQ

namespace xgboost::common {
void Mean(Context const* ctx, linalg::VectorView<float const> v, linalg::Vector<float>* out) {
  out->SetDevice(ctx->Device());
  out->Reshape(1);

  if (ctx->IsCUDA()) {
    cuda_impl::Mean(ctx, v, out->View(ctx->Device()));
  } else if (ctx->IsSycl()) {
    sycl_impl::Mean(ctx, v, out->View(ctx->Device()));
  } else {
    auto h_v = v;
    float n = v.Size();
    out->HostView()(0) =
        TransformReduce(v.Size(), ctx->Threads(), 0.0f, [&](std::size_t i) { return h_v(i) / n; });
  }
}

void SampleMean(Context const* ctx, linalg::Matrix<float> const& v, linalg::Vector<float>* out) {
  *out = linalg::Zeros<float>(ctx, std::max(v.Shape(1), decltype(v.Shape(1)){1}));
  if (!ctx->IsCUDA() && !ctx->IsSycl()) {
    auto h_v = v.HostView();
    CHECK(h_v.CContiguous());
    std::int64_t n_samples = v.Shape(0);
    SafeColl(collective::GlobalSum(ctx, linalg::MakeVec(&n_samples, 1)));
    auto n_columns = v.Shape(1);
    auto h_out = out->HostView();

    auto n_rows_f64 = static_cast<double>(n_samples);
    for (std::size_t j = 0; j < n_columns; ++j) {
      h_out(j) = TransformReduce(v.Shape(0), ctx->Threads(), 0.0,
                                 [&](std::size_t i) { return h_v(i, j) / n_rows_f64; });
    }
    SafeColl(collective::GlobalSum(ctx, h_out));
  } else {
    auto d_v = v.View(ctx->Device());
    auto d_out = out->View(ctx->Device());
    if (ctx->IsCUDA()) {
      cuda_impl::SampleMean(ctx, d_v, d_out);
    } else {
      sycl_impl::SampleMean(ctx, d_v, d_out);
    }
  }
}

void WeightedSampleMean(Context const* ctx, linalg::Matrix<float> const& v,
                        HostDeviceVector<float> const& w, linalg::Vector<float>* out) {
  *out = linalg::Zeros<float>(ctx, std::max(v.Shape(1), decltype(v.Shape(1)){1}));
  CHECK_EQ(v.Shape(0), w.Size());
  if (!ctx->IsCUDA() && !ctx->IsSycl()) {
    auto h_v = v.HostView();
    auto h_w = w.ConstHostSpan();
    auto sum_w = std::accumulate(h_w.data(), h_w.data() + h_w.size(), 0.0);
    SafeColl(collective::GlobalSum(ctx, linalg::MakeVec(&sum_w, 1)));
    CHECK_GT(sum_w, 0.0) << "weights must contain at least one non-zero value.";
    auto h_out = out->HostView();
    for (std::size_t j = 0; j < v.Shape(1); ++j) {
      h_out(j) = TransformReduce(v.Shape(0), ctx->Threads(), 0.0,
                                 [&](std::size_t i) { return h_v(i, j) / sum_w * h_w(i); });
    }
    SafeColl(collective::GlobalSum(ctx, h_out));
  } else {
    auto d_v = v.View(ctx->Device());
    w.SetDevice(ctx->Device());
    auto d_w = w.ConstDeviceSpan();
    auto d_out = out->View(ctx->Device());
    if (ctx->IsCUDA()) {
      cuda_impl::WeightedSampleMean(ctx, d_v, d_w, d_out);
    } else {
      sycl_impl::WeightedSampleMean(ctx, d_v, d_w, d_out);
    }
  }
}
}  // namespace xgboost::common
