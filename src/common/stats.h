/**
 * Copyright 2022-2026, XGBoost Contributors
 */
#ifndef XGBOOST_COMMON_STATS_H_
#define XGBOOST_COMMON_STATS_H_
#include "common.h"                      // AssertGPUSupport, AssertSYCLSupport
#include "xgboost/context.h"             // Context
#include "xgboost/host_device_vector.h"  // HostDeviceVector
#include "xgboost/linalg.h"              // Matrix, Vector
#include "xgboost/span.h"                // Span

namespace xgboost::common {
namespace cuda_impl {
void Mean(Context const* ctx, linalg::VectorView<float const> v, linalg::VectorView<float> out);

void SampleMean(Context const* ctx, linalg::MatrixView<float const> d_v,
                linalg::VectorView<float> d_out);

void WeightedSampleMean(Context const* ctx, linalg::MatrixView<float const> d_v,
                        common::Span<float const> d_w, linalg::VectorView<float> d_out);

#if !defined(XGBOOST_USE_CUDA)
inline void Mean(Context const*, linalg::VectorView<float const>, linalg::VectorView<float>) {
  common::AssertGPUSupport();
}

inline void SampleMean(Context const*, linalg::MatrixView<float const>, linalg::VectorView<float>) {
  common::AssertGPUSupport();
}

inline void WeightedSampleMean(Context const*, linalg::MatrixView<float const>,
                               common::Span<float const>, linalg::VectorView<float>) {
  common::AssertGPUSupport();
}

#endif  // !defined(XGBOOST_USE_CUDA)
}  // namespace cuda_impl

namespace sycl_impl {
void Mean(Context const* ctx, linalg::VectorView<float const> v, linalg::VectorView<float> out);

void SampleMean(Context const* ctx, linalg::MatrixView<float const> v,
                linalg::VectorView<float> out);

void WeightedSampleMean(Context const* ctx, linalg::MatrixView<float const> v,
                        common::Span<float const> w, linalg::VectorView<float> out);

#if !defined(XGBOOST_USE_SYCL)
inline void Mean(Context const*, linalg::VectorView<float const>, linalg::VectorView<float>) {
  common::AssertSYCLSupport();
}

inline void SampleMean(Context const*, linalg::MatrixView<float const>, linalg::VectorView<float>) {
  common::AssertSYCLSupport();
}

inline void WeightedSampleMean(Context const*, linalg::MatrixView<float const>,
                               common::Span<float const>, linalg::VectorView<float>) {
  common::AssertSYCLSupport();
}

#endif  // !defined(XGBOOST_USE_SYCL)
}  // namespace sycl_impl

/**
 * @brief Calculate the mean value of a vector.
 */
void Mean(Context const* ctx, linalg::VectorView<float const> v, linalg::Vector<float>* out);

/**
 * @brief Calculate the mean value for the first axis.
 */
void SampleMean(Context const* ctx, linalg::Matrix<float> const& v, linalg::Vector<float>* out);

/**
 * @brief Calculate the weighted mean value for the first axis, weights are assumed to be
 *        equal to or greater than zero.
 */
void WeightedSampleMean(Context const* ctx, linalg::Matrix<float> const& v,
                        HostDeviceVector<float> const& w, linalg::Vector<float>* out);
}  // namespace xgboost::common
#endif  // XGBOOST_COMMON_STATS_H_
