/**
 * Copyright 2025, XGBoost Contributors
 */
#include <dmlc/registry.h>
#include <thrust/for_each.h>  // for for_each_n

#include "../common/cuda_compat.cuh"  // for CUDA compatibility
#include "../common/cuda_context.cuh"
#include "../common/cuda_rt_utils.h"
#include "../common/kernel.h"
#include "prediction_kernel.h"
#include "xgboost/linalg.h"  // for UnravelIndex

namespace xgboost::predictor {
DMLC_REGISTRY_FILE_TAG(prediction_cuda);
namespace {
void AddInterceptCUDA(Context const* ctx, linalg::MatrixView<float const> intercept,
                      linalg::MatrixView<float const> tree_sum, linalg::MatrixView<float> predt) {
  curt::SetDevice(ctx->Ordinal());
  bool const per_row = intercept.Shape(0) != 1;
  bool const per_output = intercept.Shape(1) != 1;
  thrust::for_each_n(ctx->CUDACtx()->CTP(), dh::make_counting_iterator(0ul), predt.Size(),
                     [=] XGBOOST_DEVICE(std::size_t k) mutable {
                       auto [i, j] = linalg::UnravelIndex(k, predt.Shape());
                       predt(i, j) =
                           tree_sum(i, j) + intercept(per_row ? i : 0, per_output ? j : 0);
                     });
}
common::KernelRegistration<AddInterceptKernel> const kAddInterceptCUDA{DeviceOrd::kCUDA,
                                                                       &AddInterceptCUDA};
}  // namespace
}  // namespace xgboost::predictor
