/**
 * Copyright 2022-2026, XGBoost Contributors
 */

#include <thrust/iterator/discard_iterator.h>  // for make_discard_iterator
#include <thrust/reduce.h>                     // for reduce_by_key

#include <cstddef>                       // size_t
#include <cub/device/device_reduce.cuh>  // for DeviceReduce
#include <cuda/std/functional>           // for plus
#include <functional>                    // for equal_to

#include "../collective/aggregator.h"  // for GlobalSum
#include "cuda_compat.cuh"             // for CUDA compatibility
#include "cuda_context.cuh"            // CUDAContext
#include "device_helpers.cuh"          // dh::MakeTransformIterator, Reduce
#include "stats.h"
#include "xgboost/base.h"     // for XGBOOST_DEVICE
#include "xgboost/context.h"  // for Context
#include "xgboost/linalg.h"   // for MatrixView, VectorView

namespace xgboost::common::cuda_impl {
void Mean(Context const* ctx, linalg::VectorView<float const> v, linalg::VectorView<float> out) {
  float n = v.Size();
  auto it = dh::MakeTransformIterator<float>(
      dh::make_counting_iterator(0ul), [=] XGBOOST_DEVICE(std::size_t i) { return v(i) / n; });
  std::size_t bytes;
  CHECK_EQ(out.Size(), 1);
  auto s = ctx->CUDACtx()->Stream();
  dh::safe_cuda(cub::DeviceReduce::Sum(nullptr, bytes, it, out.Values().data(), v.Size(), s));
  dh::TemporaryArray<char> temp{bytes};
  dh::safe_cuda(
      cub::DeviceReduce::Sum(temp.data().get(), bytes, it, out.Values().data(), v.Size(), s));
}

void SampleMean(Context const* ctx, linalg::MatrixView<float const> d_v,
                linalg::VectorView<float> d_out) {
  auto n_samples = d_v.Shape(0);
  auto n_total_samples = n_samples;
  auto cpu = ctx->MakeCPU();
  SafeColl(collective::GlobalSum(&cpu, linalg::MakeVec(&n_total_samples, 1)));
  auto column_it = dh::MakeTransformIterator<std::size_t>(dh::make_counting_iterator(0ul),
                                                          [=] XGBOOST_DEVICE(std::size_t i) {
                                                            auto cidx = i / n_samples;
                                                            return cidx;
                                                          });
  auto n_rows_f64 = static_cast<double>(n_total_samples);
  auto val_it = dh::MakeTransformIterator<double>(dh::make_counting_iterator(0ul),
                                                  [=] XGBOOST_DEVICE(std::size_t i) -> double {
                                                    auto cidx = i / n_samples;
                                                    auto ridx = i % n_samples;
                                                    return d_v(ridx, cidx) / n_rows_f64;
                                                  });
  auto cuctx = ctx->CUDACtx();
  thrust::reduce_by_key(cuctx->CTP(), column_it, column_it + d_v.Size(), val_it,
                        thrust::make_discard_iterator(), d_out.Values().data(), std::equal_to<>{},
                        cuda::std::plus<double>{});
  SafeColl(collective::GlobalSum(ctx, d_out));
}

void WeightedSampleMean(Context const* ctx, linalg::MatrixView<float const> d_v,
                        common::Span<float const> d_w, linalg::VectorView<float> d_out) {
  CHECK(d_v.CContiguous());
  auto n_rows = d_v.Shape(0);
  // The use of `cidx = i / n_rows` does not imply the input is column-major, it simply
  // states the order of the reduction operator, and we want to reduce over the first
  // dimension (rows). `thrust::reduce_by_key` requires all keys within the same reduction
  // segment to be next to each other. `array(ridx, cidx)` can be used with any memory
  // layout.
  auto column_it = dh::MakeTransformIterator<std::size_t>(dh::make_counting_iterator(0ul),
                                                          [=] XGBOOST_DEVICE(std::size_t i) {
                                                            auto cidx = i / n_rows;
                                                            return cidx;
                                                          });
  auto cuctx = ctx->CUDACtx();
  auto sum_w =
      dh::Reduce(cuctx->CTP(), d_w.data(), d_w.data() + d_w.size(), 0.0, cuda::std::plus<double>{});
  auto cpu = ctx->MakeCPU();
  SafeColl(collective::GlobalSum(&cpu, linalg::MakeVec(&sum_w, 1)));
  CHECK_GT(sum_w, 0.0) << "weights must contain at least one non-zero value.";
  auto val_it = dh::MakeTransformIterator<double>(dh::make_counting_iterator(0ul),
                                                  [=] XGBOOST_DEVICE(std::size_t i) -> double {
                                                    auto cidx = i / n_rows;
                                                    auto ridx = i % n_rows;
                                                    return d_v(ridx, cidx) / sum_w * d_w(ridx);
                                                  });
  thrust::reduce_by_key(cuctx->CTP(), column_it, column_it + d_v.Size(), val_it,
                        thrust::make_discard_iterator(), d_out.Values().data(), std::equal_to<>{},
                        cuda::std::plus<double>{});
  SafeColl(collective::GlobalSum(ctx, d_out));
}
}  // namespace xgboost::common::cuda_impl
