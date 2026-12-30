/**
 * Copyright 2026, XGBoost Contributors
 */
#ifndef TESTS_CPP_COMMON_TEST_STATS_H_
#define TESTS_CPP_COMMON_TEST_STATS_H_

#include <xgboost/context.h>  // for Context

namespace xgboost::common {
void TestMean(Context const* ctx);

void TestSampleMean(Context const* ctx);

void TestWeightedSampleMean(Context const* ctx);
}  // namespace xgboost::common

#endif  // TESTS_CPP_COMMON_TEST_STATS_H_
