/**
 * Copyright 2026, XGBoost Contributors
 */
#include <gtest/gtest.h>
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wtautological-constant-compare"
#pragma GCC diagnostic ignored "-W#pragma-messages"
#include <xgboost/context.h>
#pragma GCC diagnostic pop

#include "../common/test_stats.h"  // for TestMean, TestSampleMean, TestWeightedSampleMean

namespace xgboost::common {
TEST(SyclStats, Mean) {
  Context ctx;
  ctx.UpdateAllowUnknown(Args{{"device", "sycl"}});
  TestMean(&ctx);
}

TEST(SyclStats, SampleMean) {
  Context ctx;
  ctx.UpdateAllowUnknown(Args{{"device", "sycl"}});
  TestSampleMean(&ctx);
}

TEST(SyclStats, WeightedSampleMean) {
  Context ctx;
  ctx.UpdateAllowUnknown(Args{{"device", "sycl"}});
  TestWeightedSampleMean(&ctx);
}
}  // namespace xgboost::common
