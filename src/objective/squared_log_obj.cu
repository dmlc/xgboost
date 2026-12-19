/**
 * Copyright 2026, XGBoost Contributors
 * \file squared_log_obj.cu
 * \brief CUDA implementations of the squared-log objective kernels.
 */
#include <dmlc/registry.h>

#include "elementwise_objective.cuh"
#include "squared_log_obj.h"

namespace xgboost::obj {
DMLC_REGISTRY_FILE_TAG(squared_log_kernel_cuda);
namespace {
auto const kRegisterSquaredLog1pTransformCuda =
    elementwise::RegisterTransformCuda<SquaredLog1pTransform>();
auto const kRegisterSquaredLog1pPredTransformCuda =
    elementwise::RegisterTransformCuda<SquaredLog1pPredTransform>();
auto const kRegisterSquaredLogGradientCuda =
    elementwise::RegisterGradientCuda<SquaredLogGradient>();
auto const kRegisterSquaredLog1pGradientCuda =
    elementwise::RegisterGradientCuda<SquaredLog1pGradient>();
auto const kRegisterSquaredLogValidationCuda =
    elementwise::RegisterValidationCuda<SquaredLogLabelCheck>();
}  // namespace
}  // namespace xgboost::obj
