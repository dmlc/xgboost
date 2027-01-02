/**
 * Copyright 2026, XGBoost Contributors
 * \file pseudohuber_obj.cc
 * \brief SYCL implementation of the pseudo-Huber objective kernel.
 */
#include "../../../src/objective/pseudohuber_obj.h"  // for PseudoHuberGradient

#include <dmlc/registry.h>

#include "elementwise_objective.h"

namespace xgboost::sycl::obj {
DMLC_REGISTRY_FILE_TAG(pseudohuber_kernel_sycl);

namespace {
auto const kRegisterPseudoHuberGradient =
    xgboost::sycl::obj::elementwise::RegisterGradient<xgboost::obj::PseudoHuberGradient>();
}  // namespace
}  // namespace xgboost::sycl::obj
