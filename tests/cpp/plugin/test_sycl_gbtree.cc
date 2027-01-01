/**
 * Copyright 2026, XGBoost contributors
 */
#include <gtest/gtest.h>
#include <xgboost/context.h>
#include <xgboost/host_device_vector.h>

#include <memory>  // for unique_ptr

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wtautological-constant-compare"
#include "../../../src/gbm/gbtree.h"
#pragma GCC diagnostic pop

#include "../helpers.h"

namespace xgboost::gbm {
// The SYCL updater returns no leaf positions for a group with negative hessian, so only some
// groups add the new trees to the prediction cache.
TEST(SyclGBTree, PredictionCacheNegativeHessian) {
  bst_idx_t constexpr kRows = 64, kCols = 4;
  bst_target_t constexpr kGroups = 3;
  Context ctx;
  ctx.UpdateAllowUnknown(Args{{"device", "sycl"}});
  LearnerModelState mparam{MakeMP(kCols, .5, kGroups, ctx.Device())};
  std::unique_ptr<GradientBooster> p_gbm{GradientBooster::Create("gbtree", &ctx, &mparam)};
  auto& gbtree = dynamic_cast<GBTree&>(*p_gbm);
  gbtree.Configure({{"tree_method", "hist"}});

  auto p_m = RandomDataGenerator{kRows, kCols, 0}.GenerateDMatrix();
  for (int i = 0; i < 3; ++i) {
    auto gpair = GenerateRandomGradients(&ctx, kRows, kGroups, 0.1f, 1.0f);
    if (i == 1) {
      auto h_gpair = gpair.gpair.HostView();
      h_gpair(0, 1) = GradientPair{h_gpair(0, 1).GetGrad(), -0.1f};
    }
    gbtree.DoBoost(p_m, &gpair, nullptr);

    // A new DMatrix has no cache.
    HostDeviceVector<float> cached, fresh;
    gbtree.PredictBatch(p_m, &cached, false, 0, 0);
    gbtree.PredictBatch(RandomDataGenerator{kRows, kCols, 0}.GenerateDMatrix(), &fresh, false, 0,
                        0);
    ASSERT_EQ(cached.Size(), fresh.Size());
    for (std::size_t j = 0; j < cached.Size(); ++j) {
      ASSERT_NEAR(cached.ConstHostVector()[j], fresh.ConstHostVector()[j], 1e-5f);
    }
  }
}
}  // namespace xgboost::gbm
