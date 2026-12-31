/**
 * Copyright 2026, XGBoost Contributors
 */
#include <gtest/gtest.h>
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wtautological-constant-compare"
#pragma GCC diagnostic ignored "-W#pragma-messages"
#include <xgboost/context.h>
#pragma GCC diagnostic pop

#include "../../../src/tree/fit_stump.h"  // for FitStump
#include "../tree/test_fit_stump.h"       // for TestFitStump

namespace xgboost::tree {
TEST(SyclInitEstimation, FitStump) {
  Context ctx;
  ctx.UpdateAllowUnknown(Args{{"device", "sycl"}});
  TestFitStump(&ctx);
}

TEST(SyclInitEstimation, FitStumpStaysOnDevice) {
  Context ctx;
  ctx.UpdateAllowUnknown(Args{{"device", "sycl"}});
  std::size_t constexpr kRows = 16, kTargets = 2;
  linalg::Matrix<GradientPair> gpair;
  gpair.SetDevice(ctx.Device());
  gpair.Reshape(kRows, kTargets);
  gpair.Data()->Fill(GradientPair{1.0f, 1.0f});

  linalg::Vector<float> out;
  FitStump(&ctx, gpair, kTargets, &out);
  ASSERT_FALSE(gpair.Data()->HostCanRead());
  ASSERT_FALSE(out.Data()->HostCanRead());
}
}  // namespace xgboost::tree
