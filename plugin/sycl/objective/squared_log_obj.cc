/**
 * Copyright 2026, XGBoost Contributors
 * \file squared_log_obj.cc
 * \brief SYCL implementation of the squared log error objective kernels.
 */
#include "../../../src/objective/squared_log_obj.h"  // for SquaredLogGradient

#include <dmlc/registry.h>

#include "elementwise_objective.h"

namespace xgboost::sycl::obj {
DMLC_REGISTRY_FILE_TAG(squared_log_kernel_sycl);

namespace {
auto const kRegisterSquaredLog1pTransform =
    xgboost::sycl::obj::elementwise::RegisterTransform<xgboost::obj::SquaredLog1pTransform>();
auto const kRegisterSquaredLog1pPredTransform =
    xgboost::sycl::obj::elementwise::RegisterTransform<xgboost::obj::SquaredLog1pPredTransform>();
auto const kRegisterSquaredLogGradient =
    xgboost::sycl::obj::elementwise::RegisterGradient<xgboost::obj::SquaredLogGradient>();
auto const kRegisterSquaredLog1pGradient =
    xgboost::sycl::obj::elementwise::RegisterGradient<xgboost::obj::SquaredLog1pGradient>();
auto const kRegisterSquaredLogValidation =
    xgboost::sycl::obj::elementwise::RegisterValidation<xgboost::obj::SquaredLogLabelCheck>();
}  // namespace
}  // namespace xgboost::sycl::obj
