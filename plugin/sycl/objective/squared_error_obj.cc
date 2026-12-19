/**
 * Copyright 2026, XGBoost Contributors
 * \file squared_error_obj.cc
 * \brief SYCL implementation of the squared-error objective kernel.
 */
#include "../../../src/objective/squared_error_obj.h"  // for SquaredErrorGradient

#include <dmlc/registry.h>

#include "elementwise_objective.h"

namespace xgboost::sycl::obj {
DMLC_REGISTRY_FILE_TAG(squared_error_kernel_sycl);

namespace {
auto const kRegisterSquaredErrorGradient =
    xgboost::sycl::obj::elementwise::RegisterGradient<xgboost::obj::SquaredErrorGradient>();
}  // namespace
}  // namespace xgboost::sycl::obj
