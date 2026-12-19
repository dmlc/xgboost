/**
 * Copyright 2026, XGBoost Contributors
 */
#include <gtest/gtest.h>

#include <algorithm>  // std::fill, std::max, std::min
#include <memory>     // std::unique_ptr
#include <thread>     // std::thread
#include <vector>     // std::vector

#include "../../../src/objective/radix_select.h"
#include "../collective/test_worker.h"   // for TestDistributedGlobal
#include "../helpers.h"                  // for MakeCUDACtx
#include "xgboost/context.h"             // for Context
#include "xgboost/data.h"                // for MetaInfo
#include "xgboost/host_device_vector.h"  // for HostDeviceVector
#include "xgboost/learner.h"             // for Learner
#include "xgboost/linalg.h"              // for Matrix, Vector
#include "xgboost/objective.h"           // for ObjFunction

namespace xgboost::obj {
namespace {
void CheckSelection(Context const* ctx, linalg::Matrix<float> const& values,
                    HostDeviceVector<float> const& weights, HostDeviceVector<float> const& alphas,
                    std::vector<float> const& expected) {
  linalg::Vector<float> out;
  RadixSelect(ctx, values, weights, alphas, expected.size(), &out);
  EXPECT_EQ(out.Data()->ConstHostVector(), expected) << ctx->DeviceName();
}

void TestRadixSelect(Context const* ctx) {
  linalg::Matrix<float> values{
      {-100.0f, 9.0f, 3.0f, -4.0f, 2.0f, 0.0f, 1.0f, 2.0f, 1.0e20f, 1.0f}, {5, 2}, ctx->Device()};
  HostDeviceVector<float> endpoints{0.0f, 0.5f, 1.0f};
  HostDeviceVector<float> quartiles{0.25f, 0.5f, 0.75f};

  // Results are grouped by column, with alpha varying fastest.
  CheckSelection(ctx, values, HostDeviceVector<float>{}, endpoints,
                 {-100.0f, 2.0f, 1.0e20f, -4.0f, 1.0f, 9.0f});
  CheckSelection(ctx, values, {0.0f, 1.0f, 2.0f, 4.0f, 8.0f}, quartiles,
                 {1.0f, 1.0e20f, 1.0e20f, 1.0f, 1.0f, 2.0f});

  // Only positive weights count at the endpoints, even below one fixed-point unit.
  constexpr float kTiny = 0x1p-80f;
  CheckSelection(ctx, values, {0.0f, kTiny, 1.0f, 0.0f, kTiny}, endpoints,
                 {2.0f, 2.0f, 1.0e20f, -4.0f, 0.0f, 1.0f});
  CheckSelection(ctx, values, HostDeviceVector<float>(5, 0.0f), quartiles,
                 {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});
}

void TestDistributedRadixSelect(Context const* ctx) {
  auto rank = collective::GetRank();
  HostDeviceVector<float> quartiles{0.25f, 0.5f, 0.75f};
  auto check = [&](linalg::Matrix<float> const& values, HostDeviceVector<float> const& weights) {
    CheckSelection(ctx, values, HostDeviceVector<float>{}, quartiles, {0.0f, 1.0f, 2.0f});
    // Global weights [1, 1, 4, 4] put the median at 2. Per-worker scales would give 1.
    CheckSelection(ctx, values, weights, quartiles, {2.0f, 2.0f, 3.0f});
  };

  // The same global sample must give the same quartiles for either partition.
  auto first = static_cast<float>(2 * rank);
  linalg::Matrix<float> local{{first, first + 1.0f}, {2, 1}, ctx->Device()};
  check(local, HostDeviceVector<float>(2, rank == 0 ? 1.0f : 4.0f));

  SCOPED_TRACE("Empty worker");
  if (rank == 0) {
    check(linalg::Matrix<float>{}, HostDeviceVector<float>{});
  } else {
    check(linalg::Matrix<float>{{0.0f, 1.0f, 2.0f, 3.0f}, {4, 1}, ctx->Device()},
          {1.0f, 1.0f, 4.0f, 4.0f});
  }
}
}  // namespace

TEST(ObjectiveRadixSelect, Select) {
  Context ctx;
  TestRadixSelect(&ctx);
#if defined(XGBOOST_USE_CUDA)
  ctx = MakeCUDACtx(0);
  TestRadixSelect(&ctx);
#endif  // defined(XGBOOST_USE_CUDA)
}

#if defined(XGBOOST_USE_CUDA)
TEST(ObjectiveRadixSelect, GPUWeightedMedianTie) {
  auto ctx = MakeCUDACtx(0);
  // Each label has one unit weight and the same number of tiny weights. Adding the unit
  // weight first can lose the tiny weights in a double accumulator. A tie selects 0.
  constexpr std::size_t kHalf = 1 << 16;
  auto values = linalg::Zeros<float>(&ctx, 2 * kHalf, 1);
  auto& labels = values.Data()->HostVector();
  std::fill(labels.begin() + kHalf, labels.end(), 1.0f);
  HostDeviceVector<float> weights(2 * kHalf, 0x1p-54f);
  weights.HostVector().front() = 1.0f;
  weights.HostVector().back() = 1.0f;
  CheckSelection(&ctx, values, weights, {0.5f}, {0.0f});
}
#endif  // defined(XGBOOST_USE_CUDA)

TEST(ObjectiveRadixSelect, Distributed) {
  collective::TestDistributedGlobal(2, [] {
    Context ctx;
    collective::GetWorkerLocalThreads(collective::GetWorldSize(), &ctx);
    TestDistributedRadixSelect(&ctx);
  });
}

#if defined(XGBOOST_USE_NCCL)
TEST(ObjectiveRadixSelect, MGPUDistributed) {
  if (curt::AllVisibleGPUs() < 2) {
    GTEST_SKIP();
  }
  collective::TestDistributedGlobal(2, [] {
    auto ctx = MakeCUDACtx(DistGpuIdx());
    TestDistributedRadixSelect(&ctx);
  });
}
#endif  // defined(XGBOOST_USE_NCCL)

TEST(ObjectiveRadixSelect, DistributedAbsoluteError) {
  constexpr bst_target_t n_targets{3};
  auto n_workers =
      static_cast<int>(std::max(1u, std::min(4u, std::thread::hardware_concurrency())));
  collective::TestDistributedGlobal(n_workers, [n_workers, n_targets] {
    auto rank = collective::GetRank();
    Context ctx;
    collective::GetWorkerLocalThreads(collective::GetWorldSize(), &ctx);
    auto empty = n_workers > 1 && rank == n_workers - 1;

    MetaInfo info;
    info.num_row_ = empty ? 0 : 2;
    info.labels.ModifyInplace(
        [&](HostDeviceVector<float>* labels, common::Span<std::size_t> shape) {
          labels->Resize(info.num_row_ * n_targets);
          shape[0] = info.num_row_;
          // The learner supplies the target dimension even on an empty worker.
          shape[1] = n_targets;
          if (!empty) {
            auto first = static_cast<float>(2 * rank);
            labels->HostVector() = {first,        first + 100.0f, first + 200.0f,
                                    first + 1.0f, first + 101.0f, first + 201.0f};
          }
        });

    std::unique_ptr<ObjFunction> objective{ObjFunction::Create("reg:absoluteerror", &ctx)};
    objective->Configure({});
    linalg::Vector<float> base_score;
    objective->InitEstimation(info, &base_score);

    ASSERT_EQ(base_score.Size(), n_targets);
    auto n_values = 2 * (n_workers > 1 ? n_workers - 1 : 1);
    auto expected = static_cast<float>(n_values / 2 - 1);
    for (bst_target_t target{0}; target < n_targets; ++target) {
      ASSERT_EQ(base_score(target), expected + 100.0f * target);
    }

    HostDeviceVector<float> predictions(info.num_row_ * n_targets, 0.0f);
    linalg::Matrix<GradientPair> gpair;
    objective->GetGradient(predictions, info, 0, &gpair);
    ASSERT_EQ(gpair.Shape(1), n_targets);
  });
}

TEST(ObjectiveRadixSelect, DistributedAbsoluteErrorLearner) {
  constexpr bst_target_t n_targets{3};
  constexpr auto n_workers = 2;
  collective::TestDistributedGlobal(n_workers, [n_workers, n_targets] {
    auto rank = collective::GetRank();
    auto empty = n_workers > 1 && rank == n_workers - 1;
    auto Xy =
        RandomDataGenerator{empty ? 0ul : 2ul, 1, 0.0f}.Targets(n_targets).GenerateDMatrix(!empty);

    std::unique_ptr<Learner> learner{Learner::Create({Xy})};
    learner->Configure({{"objective", "reg:absoluteerror"},
                        {"tree_method", "hist"},
                        {"max_depth", "1"},
                        {"min_child_weight", "0"}});
    learner->UpdateOneIter(0, Xy);

    ASSERT_EQ(learner->Groups(), n_targets);
    Json config{Object{}};
    learner->SaveConfig(&config);
    auto base_score = GetBaseScore(config);
    ASSERT_EQ(base_score.size(), n_targets);

    // A new label-less matrix during continuation is normalized by the learner as well.
    auto next =
        RandomDataGenerator{empty ? 0ul : 2ul, 1, 0.0f}.Targets(n_targets).GenerateDMatrix(!empty);
    learner->UpdateOneIter(1, next);
    ASSERT_EQ(next->Info().labels.Shape(1), n_targets);
  });
}

TEST(ObjectiveRadixSelect, DistributedQuantile) {
  constexpr bst_target_t n_targets{3};
  auto n_workers =
      static_cast<int>(std::max(1u, std::min(4u, std::thread::hardware_concurrency())));
  collective::TestDistributedGlobal(n_workers, [n_workers, n_targets] {
    auto rank = collective::GetRank();
    Context ctx;
    collective::GetWorkerLocalThreads(collective::GetWorldSize(), &ctx);
    auto empty = n_workers > 1 && rank == n_workers - 1;

    MetaInfo info;
    info.num_row_ = empty ? 0 : 2;
    info.labels.ModifyInplace(
        [&](HostDeviceVector<float>* labels, common::Span<std::size_t> shape) {
          labels->Resize(info.num_row_);
          shape[0] = info.num_row_;
          shape[1] = empty ? 0 : 1;
          if (!empty) {
            auto first = static_cast<float>(2 * rank);
            labels->HostVector() = {first, first + 1.0f};
          }
        });

    std::unique_ptr<ObjFunction> objective{ObjFunction::Create("reg:quantileerror", &ctx)};
    objective->Configure({{"quantile_alpha", "[0.25, 0.5, 0.75]"}});
    linalg::Vector<float> base_score;
    objective->InitEstimation(info, &base_score);

    ASSERT_EQ(base_score.Size(), n_targets);
    auto n_values = 2 * (n_workers > 1 ? n_workers - 1 : 1);
    ASSERT_EQ(base_score(0), static_cast<float>((n_values + 3) / 4 - 1));
    ASSERT_EQ(base_score(1), static_cast<float>(n_values / 2 - 1));
    ASSERT_EQ(base_score(2), static_cast<float>((3 * n_values + 3) / 4 - 1));

    HostDeviceVector<float> predictions(info.num_row_ * n_targets, 0.0f);
    linalg::Matrix<GradientPair> gpair;
    objective->GetGradient(predictions, info, 0, &gpair);
    ASSERT_EQ(gpair.Shape(1), n_targets);
  });
}
}  // namespace xgboost::obj
