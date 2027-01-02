/**
 * Copyright 2021-2026, XGBoost contributors.
 */
#include <gtest/gtest.h>
#include <xgboost/gradient.h>      // for GradientContainer
#include <xgboost/learner.h>       // for Learner
#include <xgboost/linalg.h>        // for Make1dInterface
#include <xgboost/tree_model.h>    // for RegTree
#include <xgboost/tree_updater.h>  // for TreeUpdater

#include <algorithm>  // for transform
#include <cmath>      // for abs
#include <cstddef>    // for size_t
#include <cstdint>    // for int32_t
#include <limits>
#include <memory>  // for shared_ptr, unique_ptr
#include <random>  // for mt19937, normal_distribution
#include <string>  // for string, to_string
#include <vector>  // for vector

#include "../../../src/tree/common_row_partitioner.h"
#include "../../../src/tree/param.h"    // for TrainParam
#include "../collective/test_worker.h"  // for TestDistributedGlobal
#include "../filesystem.h"              // for TemporaryDirectory
#include "../helpers.h"
#include "test_partitioner.h"

namespace xgboost::tree {
namespace {
std::vector<float> GenerateHess(size_t n_samples) {
  auto grad = GenerateRandomGradients(n_samples);
  std::vector<float> hess(grad.Size());
  std::transform(grad.HostVector().cbegin(), grad.HostVector().cend(), hess.begin(),
                 [](auto gpair) { return gpair.GetHess(); });
  return hess;
}
}  // anonymous namespace

TEST(Approx, Partitioner) {
  size_t n_samples = 1024, n_features = 1, base_rowid = 0;
  Context ctx;
  ctx.InitAllowUnknown(Args{});
  CommonRowPartitioner partitioner{&ctx, n_samples, base_rowid};
  ASSERT_EQ(partitioner.base_rowid, base_rowid);
  ASSERT_EQ(partitioner.Size(), 1);
  ASSERT_EQ(partitioner.Partitions()[0].Size(), n_samples);

  auto const Xy = RandomDataGenerator{n_samples, n_features, 0}.GenerateDMatrix(true);
  auto hess = GenerateHess(n_samples);
  std::vector<CPUExpandEntry> candidates{{0, 0}};
  candidates.front().split.loss_chg = 0.4;

  for (auto const& page : Xy->GetBatches<GHistIndexMatrix>(&ctx, {64, hess, true})) {
    bst_feature_t const split_ind = 0;
    {
      auto min_value = -std::numeric_limits<float>::infinity();
      RegTree tree;
      CommonRowPartitioner partitioner{&ctx, n_samples, base_rowid};
      GetSplit(&tree, min_value, &candidates);
      partitioner.UpdatePosition(&ctx, page, candidates, tree.HostScView());
      ASSERT_EQ(partitioner.Size(), 3);
      ASSERT_EQ(partitioner[1].Size(), 0);
      ASSERT_EQ(partitioner[2].Size(), n_samples);
    }
    {
      CommonRowPartitioner partitioner{&ctx, n_samples, base_rowid};
      auto ptr = page.cut.Ptrs()[split_ind + 1];
      float split_value = page.cut.Values().at(ptr / 2);
      RegTree tree;
      GetSplit(&tree, split_value, &candidates);
      partitioner.UpdatePosition(&ctx, page, candidates, tree.HostScView());

      {
        auto left_nidx = tree[RegTree::kRoot].LeftChild();
        auto const& elem = partitioner[left_nidx];
        ASSERT_LT(elem.Size(), n_samples);
        ASSERT_GT(elem.Size(), 1);
        for (auto& it : elem) {
          auto value = page.cut.Values().at(page.index[it]);
          ASSERT_LE(value, split_value);
        }
      }
      {
        auto right_nidx = tree[RegTree::kRoot].RightChild();
        auto const& elem = partitioner[right_nidx];
        for (auto& it : elem) {
          auto value = page.cut.Values().at(page.index[it]);
          ASSERT_GT(value, split_value) << it;
        }
      }
    }
  }
}

TEST(Approx, InteractionConstraint) {
  auto constexpr kRows = 32;
  auto constexpr kCols = 16;
  auto p_dmat = RandomDataGenerator{kRows, kCols, 0.6f}.GenerateDMatrix();
  Context ctx;

  GradientContainer gpair = GenerateRandomGradients(&ctx, kRows, 1);

  ObjInfo task{ObjInfo::kRegression};
  {
    // With constraints
    RegTree tree{1, kCols};

    std::unique_ptr<TreeUpdater> updater{TreeUpdater::Create("grow_histmaker", &ctx, &task)};
    TrainParam param;
    param.UpdateAllowUnknown(
        Args{{"interaction_constraints", "[[0, 1]]"}, {"num_feature", std::to_string(kCols)}});
    std::vector<HostDeviceVector<bst_node_t>> position(1);
    updater->Configure(Args{});
    updater->Update(&param, &gpair, p_dmat.get(), position, {&tree});

    ASSERT_EQ(tree.NumExtraNodes(), 4);
    ASSERT_EQ(tree[0].SplitIndex(), 1);

    ASSERT_EQ(tree[tree[0].LeftChild()].SplitIndex(), 0);
    ASSERT_EQ(tree[tree[0].RightChild()].SplitIndex(), 0);
  }
  {
    // Without constraints
    RegTree tree{1u, kCols};

    std::unique_ptr<TreeUpdater> updater{TreeUpdater::Create("grow_histmaker", &ctx, &task)};
    std::vector<HostDeviceVector<bst_node_t>> position(1);
    TrainParam param;
    param.Init(Args{});
    updater->Configure(Args{});
    updater->Update(&param, &gpair, p_dmat.get(), position, {&tree});

    ASSERT_EQ(tree.NumExtraNodes(), 10);
    ASSERT_EQ(tree[0].SplitIndex(), 1);

    ASSERT_NE(tree[tree[0].LeftChild()].SplitIndex(), 0);
    ASSERT_NE(tree[tree[0].RightChild()].SplitIndex(), 0);
  }
}

namespace {
struct SyntheticRegression {
  std::vector<float> x;
  std::vector<float> y;
  std::size_t n_rows;
  bst_feature_t n_cols;
};

SyntheticRegression MakeNonlinearRegression(std::size_t n_rows, bst_feature_t n_cols,
                                            std::uint32_t seed = 0, bool positive_y = false) {
  std::mt19937 rng{seed};
  std::normal_distribution<float> dist{0.0f, 1.0f};
  SyntheticRegression data;
  data.n_rows = n_rows;
  data.n_cols = n_cols;
  data.x.resize(n_rows * n_cols);
  data.y.resize(n_rows);
  for (std::size_t i = 0; i < n_rows; ++i) {
    for (bst_feature_t j = 0; j < n_cols; ++j) {
      data.x[i * n_cols + j] = dist(rng);
    }
    float x0 = data.x[i * n_cols];
    float x1 = data.x[i * n_cols + 1];
    float target = x0 * x0 + x1;
    data.y[i] = positive_y ? std::abs(target) + 0.1f : target;
  }
  return data;
}

std::shared_ptr<DMatrix> MakeDMatrix(SyntheticRegression const& data,
                                     std::vector<float> const& weights = {}) {
  auto dmat = GetDMatrixFromData(data.x, data.n_rows, data.n_cols);
  dmat->SetInfo("label", linalg::Make1dInterface(data.y.data(), data.y.size()));
  if (!weights.empty()) {
    dmat->SetInfo("weight", linalg::Make1dInterface(weights.data(), weights.size()));
  }
  return dmat;
}

std::vector<float> TrainAndPredictApprox(std::shared_ptr<DMatrix> dmat, Args extra_args,
                                         std::int32_t n_rounds) {
  auto learner = std::unique_ptr<Learner>{Learner::Create({dmat})};
  Args cfg{{"tree_method", "approx"}, {"max_bin", "16"}, {"nthread", "1"}};
  cfg.insert(cfg.end(), extra_args.begin(), extra_args.end());
  learner->Configure(cfg);
  learner->Configure();
  for (std::int32_t i = 0; i < n_rounds; ++i) {
    learner->UpdateOneIter(i, dmat);
  }
  HostDeviceVector<float> preds;
  learner->Predict(dmat, false, &preds, 0, 0);
  return preds.HostVector();
}
}  // anonymous namespace

TEST(Approx, SketchNotReusedAfterSubsample) {
  auto data = MakeNonlinearRegression(1024, 5, 0);
  auto fresh = MakeDMatrix(data);
  auto used = MakeDMatrix(data);

  TrainAndPredictApprox(used, {{"objective", "reg:squarederror"}, {"subsample", "0.5"}}, 1);

  auto expected = TrainAndPredictApprox(fresh, {{"objective", "reg:squarederror"}}, 10);
  auto actual = TrainAndPredictApprox(used, {{"objective", "reg:squarederror"}}, 10);
  ASSERT_EQ(actual, expected);
}

TEST(Approx, SketchNotReusedAfterNonConstObj) {
  {
    auto data = MakeNonlinearRegression(1024, 5, 0);
    auto fresh = MakeDMatrix(data);
    auto used = MakeDMatrix(data);

    TrainAndPredictApprox(used, {{"objective", "reg:pseudohubererror"}}, 1);

    auto expected = TrainAndPredictApprox(fresh, {{"objective", "reg:squarederror"}}, 10);
    auto actual = TrainAndPredictApprox(used, {{"objective", "reg:squarederror"}}, 10);
    ASSERT_EQ(actual, expected);
  }
  {
    auto data = MakeNonlinearRegression(1024, 5, 1, /*positive_y=*/true);
    auto fresh = MakeDMatrix(data);
    auto used = MakeDMatrix(data);

    TrainAndPredictApprox(used, {{"objective", "reg:squaredlog1perror"}, {"subsample", "0.5"}}, 1);

    auto expected = TrainAndPredictApprox(fresh, {{"objective", "reg:squaredlog1perror"}}, 10);
    auto actual = TrainAndPredictApprox(used, {{"objective", "reg:squaredlog1perror"}}, 10);
    ASSERT_EQ(actual, expected);
  }
}

TEST(Approx, SketchNotReusedAfterWeightChange) {
  auto data = MakeNonlinearRegression(1024, 5, 0);
  std::vector<float> w1(data.n_rows), w2(data.n_rows);
  for (std::size_t i = 0; i < data.n_rows; ++i) {
    float x0 = data.x[i * data.n_cols];
    w1[i] = x0 < 0.0f ? 1.0f : 1e-3f;
    w2[i] = x0 >= 0.0f ? 1.0f : 1e-3f;
  }

  auto fresh = MakeDMatrix(data, w2);
  auto used = MakeDMatrix(data, w1);
  TrainAndPredictApprox(used, {{"objective", "reg:squarederror"}}, 1);
  used->SetInfo("weight", linalg::Make1dInterface(w2.data(), w2.size()));

  auto expected = TrainAndPredictApprox(fresh, {{"objective", "reg:squarederror"}}, 10);
  auto actual = TrainAndPredictApprox(used, {{"objective", "reg:squarederror"}}, 10);
  ASSERT_EQ(actual, expected);

  // All-zero weights (with explicit base_score) followed by unit weights must rebuild cleanly.
  std::vector<float> zeros(data.n_rows, 0.0f);
  std::vector<float> ones(data.n_rows, 1.0f);
  auto fresh_ones = MakeDMatrix(data, ones);
  auto used_zeros = MakeDMatrix(data, zeros);
  TrainAndPredictApprox(used_zeros, {{"objective", "reg:squarederror"}, {"base_score", "0.5"}}, 1);
  used_zeros->SetInfo("weight", linalg::Make1dInterface(ones.data(), ones.size()));

  auto expected_ones = TrainAndPredictApprox(fresh_ones, {{"objective", "reg:squarederror"}}, 10);
  auto actual_ones = TrainAndPredictApprox(used_zeros, {{"objective", "reg:squarederror"}}, 10);
  ASSERT_EQ(actual_ones, expected_ones);

  // All-zero sampled Hessian (subsample=0) followed by full sample must rebuild cleanly.
  auto fresh_full = MakeDMatrix(data);
  auto used_zero_sub = MakeDMatrix(data);
  TrainAndPredictApprox(used_zero_sub, {{"objective", "reg:squarederror"}, {"subsample", "0.0"}},
                        1);
  auto expected_full = TrainAndPredictApprox(fresh_full, {{"objective", "reg:squarederror"}}, 10);
  auto actual_full = TrainAndPredictApprox(used_zero_sub, {{"objective", "reg:squarederror"}}, 10);
  ASSERT_EQ(actual_full, expected_full);
}

TEST(Approx, SketchNotReusedInterleavedBoosters) {
  auto data = MakeNonlinearRegression(1024, 5, 0);
  auto fresh = MakeDMatrix(data);
  auto used = MakeDMatrix(data);

  Args sq_cfg{{"tree_method", "approx"},
              {"objective", "reg:squarederror"},
              {"max_bin", "16"},
              {"nthread", "1"}};
  Args huber_cfg{{"tree_method", "approx"},
                 {"objective", "reg:pseudohubererror"},
                 {"max_bin", "16"},
                 {"nthread", "1"}};

  auto b_fresh = std::unique_ptr<Learner>{Learner::Create({fresh})};
  b_fresh->Configure(sq_cfg);
  b_fresh->Configure();

  auto b_used = std::unique_ptr<Learner>{Learner::Create({used})};
  b_used->Configure(sq_cfg);
  b_used->Configure();

  auto b_other = std::unique_ptr<Learner>{Learner::Create({used})};
  b_other->Configure(huber_cfg);
  b_other->Configure();

  b_fresh->UpdateOneIter(0, fresh);
  b_used->UpdateOneIter(0, used);
  b_other->UpdateOneIter(0, used);
  for (std::int32_t i = 1; i < 10; ++i) {
    b_fresh->UpdateOneIter(i, fresh);
    b_used->UpdateOneIter(i, used);
  }

  HostDeviceVector<float> pred_fresh, pred_used;
  b_fresh->Predict(fresh, false, &pred_fresh, 0, 0);
  b_used->Predict(used, false, &pred_used, 0, 0);
  ASSERT_EQ(pred_used.HostVector(), pred_fresh.HostVector());
}

TEST(Approx, ExternalMemorySketchNotReused) {
  auto data = MakeNonlinearRegression(1024, 5, 0);
  HostDeviceVector<float> x{data.x};

  auto make_ext = [&](common::TemporaryDirectory const& dir) {
    auto dmat = GetExternalMemoryDMatrixFromData(x, data.n_rows, data.n_cols, dir, 4);
    dmat->SetInfo("label", linalg::Make1dInterface(data.y.data(), data.y.size()));
    return dmat;
  };

  common::TemporaryDirectory dir_fresh;
  common::TemporaryDirectory dir_sub;
  common::TemporaryDirectory dir_huber;
  auto fresh = make_ext(dir_fresh);
  auto used_sub = make_ext(dir_sub);
  auto used_huber = make_ext(dir_huber);

  TrainAndPredictApprox(used_sub, {{"objective", "reg:squarederror"}, {"subsample", "0.5"}}, 1);
  TrainAndPredictApprox(used_huber, {{"objective", "reg:pseudohubererror"}}, 1);

  auto expected = TrainAndPredictApprox(fresh, {{"objective", "reg:squarederror"}}, 6);
  auto actual_sub = TrainAndPredictApprox(used_sub, {{"objective", "reg:squarederror"}}, 6);
  auto actual_huber = TrainAndPredictApprox(used_huber, {{"objective", "reg:squarederror"}}, 6);
  ASSERT_EQ(actual_sub, expected);
  ASSERT_EQ(actual_huber, expected);
}

TEST(Approx, DistributedReuseWithEmptyShard) {
  collective::TestDistributedGlobal(2, [] {
    auto rank = collective::GetRank();
    std::shared_ptr<DMatrix> fresh;
    std::shared_ptr<DMatrix> used;
    if (rank == 0) {
      auto data = MakeNonlinearRegression(512, 5, 0);
      fresh = MakeDMatrix(data);
      used = MakeDMatrix(data);
    } else {
      fresh = RandomDataGenerator{0, 5, 0.0f}.GenerateDMatrix(true);
      used = RandomDataGenerator{0, 5, 0.0f}.GenerateDMatrix(true);
    }

    TrainAndPredictApprox(used, {{"objective", "reg:pseudohubererror"}}, 1);
    auto expected = TrainAndPredictApprox(fresh, {{"objective", "reg:squarederror"}}, 4);
    auto actual = TrainAndPredictApprox(used, {{"objective", "reg:squarederror"}}, 4);
    ASSERT_EQ(actual, expected);
  });
}

TEST(Approx, CustomObjectiveDynamicHessian) {
  auto data = MakeNonlinearRegression(1024, 5, 0);

  auto make_custom_gpair = [&](std::int32_t iter, std::vector<float> const& preds) {
    GradientContainer gc;
    gc.gpair.Reshape(data.n_rows, 1);
    auto h = gc.gpair.HostView();
    for (std::size_t i = 0; i < data.n_rows; ++i) {
      float x0 = data.x[i * data.n_cols];
      // Flip heavy Hessian weight across iterations to require per-round re-sketching.
      bool heavy = (iter % 2 == 0) ? (x0 > 0.0f) : (x0 <= 0.0f);
      float hess = heavy ? 100.0f : 0.01f;
      float grad = (preds[i] - data.y[i]) * hess;
      h(i, 0) = GradientPair{grad, hess};
    }
    return gc;
  };

  // Standalone multi-round BoostOneIter with default objective (reg:squarederror) must match
  // using an explicit non-constant-Hessian objective.
  {
    auto d_default = MakeDMatrix(data);
    auto d_non_const = MakeDMatrix(data);

    auto b_default = std::unique_ptr<Learner>{Learner::Create({d_default})};
    b_default->Configure({{"tree_method", "approx"}, {"max_bin", "16"}, {"nthread", "1"}});
    b_default->Configure();

    auto b_non_const = std::unique_ptr<Learner>{Learner::Create({d_non_const})};
    b_non_const->Configure({{"tree_method", "approx"},
                            {"objective", "reg:pseudohubererror"},
                            {"max_bin", "16"},
                            {"nthread", "1"}});
    b_non_const->Configure();

    for (std::int32_t iter = 0; iter < 6; ++iter) {
      std::vector<float> p1_vec(data.n_rows, 0.5f);
      std::vector<float> p2_vec(data.n_rows, 0.5f);
      if (iter > 0) {
        HostDeviceVector<float> p1, p2;
        b_default->Predict(d_default, true, &p1, 0, 0);
        b_non_const->Predict(d_non_const, true, &p2, 0, 0);
        p1_vec = p1.HostVector();
        p2_vec = p2.HostVector();
      }
      auto g1 = make_custom_gpair(iter, p1_vec);
      auto g2 = make_custom_gpair(iter, p2_vec);
      b_default->BoostOneIter(iter, d_default, &g1);
      b_non_const->BoostOneIter(iter, d_non_const, &g2);
    }

    HostDeviceVector<float> pred_default, pred_non_const;
    b_default->Predict(d_default, false, &pred_default, 0, 0);
    b_non_const->Predict(d_non_const, false, &pred_non_const, 0, 0);
    ASSERT_EQ(pred_default.HostVector(), pred_non_const.HostVector());
  }

  // Interleaved reg:squarederror and custom-objective boosters on the same DMatrix.
  {
    auto fresh = MakeDMatrix(data);
    auto used = MakeDMatrix(data);

    Args sq_cfg{{"tree_method", "approx"},
                {"objective", "reg:squarederror"},
                {"max_bin", "16"},
                {"nthread", "1"}};
    auto b_fresh = std::unique_ptr<Learner>{Learner::Create({fresh})};
    b_fresh->Configure(sq_cfg);
    b_fresh->Configure();

    auto b_sq = std::unique_ptr<Learner>{Learner::Create({used})};
    b_sq->Configure(sq_cfg);
    b_sq->Configure();

    auto b_custom = std::unique_ptr<Learner>{Learner::Create({used})};
    b_custom->Configure({{"tree_method", "approx"}, {"max_bin", "16"}, {"nthread", "1"}});
    b_custom->Configure();

    b_fresh->UpdateOneIter(0, fresh);
    b_sq->UpdateOneIter(0, used);

    std::vector<float> p_custom(data.n_rows, 0.5f);
    auto g_custom = make_custom_gpair(0, p_custom);
    b_custom->BoostOneIter(0, used, &g_custom);

    for (std::int32_t i = 1; i < 10; ++i) {
      b_fresh->UpdateOneIter(i, fresh);
      b_sq->UpdateOneIter(i, used);
    }

    HostDeviceVector<float> pred_fresh, pred_used;
    b_fresh->Predict(fresh, false, &pred_fresh, 0, 0);
    b_sq->Predict(used, false, &pred_used, 0, 0);
    ASSERT_EQ(pred_used.HostVector(), pred_fresh.HostVector());
  }
}

TEST(Approx, SameBoosterAndInterleavedWeightChange) {
  auto data = MakeNonlinearRegression(1024, 5, 0);
  std::vector<float> w1(data.n_rows), w2(data.n_rows);
  for (std::size_t i = 0; i < data.n_rows; ++i) {
    float x0 = data.x[i * data.n_cols];
    w1[i] = x0 < 0.0f ? 1.0f : 1e-3f;
    w2[i] = x0 >= 0.0f ? 1.0f : 1e-3f;
  }

  Args sq_cfg{{"tree_method", "approx"},
              {"objective", "reg:squarederror"},
              {"max_bin", "16"},
              {"nthread", "1"}};

  // Same booster updating weights mid-training must invalidate the cached sketch.
  {
    auto fresh_w1 = MakeDMatrix(data, w1);
    auto fresh_w2 = MakeDMatrix(data, w2);
    auto used = MakeDMatrix(data, w1);

    auto b_ref = std::unique_ptr<Learner>{Learner::Create({fresh_w1, fresh_w2})};
    b_ref->Configure(sq_cfg);
    b_ref->Configure();

    auto b_used = std::unique_ptr<Learner>{Learner::Create({used})};
    b_used->Configure(sq_cfg);
    b_used->Configure();

    b_ref->UpdateOneIter(0, fresh_w1);
    b_used->UpdateOneIter(0, used);
    used->SetInfo("weight", linalg::Make1dInterface(w2.data(), w2.size()));

    for (std::int32_t i = 1; i < 10; ++i) {
      b_ref->UpdateOneIter(i, fresh_w2);
      b_used->UpdateOneIter(i, used);
    }

    HostDeviceVector<float> pred_ref, pred_used;
    b_ref->Predict(fresh_w2, false, &pred_ref, 0, 0);
    b_used->Predict(used, false, &pred_used, 0, 0);
    ASSERT_EQ(pred_used.HostVector(), pred_ref.HostVector());
  }

  // Interleaved reg:squarederror boosters with weight flip (w1 -> w2 -> w1).
  {
    auto fresh = MakeDMatrix(data, w1);
    auto used = MakeDMatrix(data, w1);

    auto b_fresh = std::unique_ptr<Learner>{Learner::Create({fresh})};
    b_fresh->Configure(sq_cfg);
    b_fresh->Configure();

    auto b1 = std::unique_ptr<Learner>{Learner::Create({used})};
    b1->Configure(sq_cfg);
    b1->Configure();

    auto b2 = std::unique_ptr<Learner>{Learner::Create({used})};
    b2->Configure(sq_cfg);
    b2->Configure();

    b_fresh->UpdateOneIter(0, fresh);
    b1->UpdateOneIter(0, used);
    used->SetInfo("weight", linalg::Make1dInterface(w2.data(), w2.size()));
    b2->UpdateOneIter(0, used);
    used->SetInfo("weight", linalg::Make1dInterface(w1.data(), w1.size()));

    for (std::int32_t i = 1; i < 10; ++i) {
      b_fresh->UpdateOneIter(i, fresh);
      b1->UpdateOneIter(i, used);
    }

    HostDeviceVector<float> pred_fresh, pred_used;
    b_fresh->Predict(fresh, false, &pred_fresh, 0, 0);
    b1->Predict(used, false, &pred_used, 0, 0);
    ASSERT_EQ(pred_used.HostVector(), pred_fresh.HostVector());
  }
}

TEST(Approx, DistributedSingleRankWeightChange) {
  collective::TestDistributedGlobal(2, [] {
    auto rank = collective::GetRank();
    auto data = MakeNonlinearRegression(512, 5, static_cast<std::uint32_t>(rank));
    std::vector<float> w1(data.n_rows), w2(data.n_rows);
    for (std::size_t i = 0; i < data.n_rows; ++i) {
      float x0 = data.x[i * data.n_cols];
      w1[i] = x0 < 0.0f ? 1.0f : 1e-3f;
      w2[i] = x0 >= 0.0f ? 1.0f : 1e-3f;
    }

    auto const& target_w = (rank == 0) ? w2 : w1;
    auto fresh_w1 = MakeDMatrix(data, w1);
    auto fresh_w2 = MakeDMatrix(data, target_w);
    auto used = MakeDMatrix(data, w1);

    Args sq_cfg{{"tree_method", "approx"},
                {"objective", "reg:squarederror"},
                {"max_bin", "16"},
                {"nthread", "1"}};
    auto b_ref = std::unique_ptr<Learner>{Learner::Create({fresh_w1, fresh_w2})};
    b_ref->Configure(sq_cfg);
    b_ref->Configure();

    auto b_used = std::unique_ptr<Learner>{Learner::Create({used})};
    b_used->Configure(sq_cfg);
    b_used->Configure();

    b_ref->UpdateOneIter(0, fresh_w1);
    b_used->UpdateOneIter(0, used);
    // Only rank 0 updates its weights; all ranks must rebuild together.
    if (rank == 0) {
      used->SetInfo("weight", linalg::Make1dInterface(w2.data(), w2.size()));
    }
    for (std::int32_t i = 1; i < 6; ++i) {
      b_ref->UpdateOneIter(i, fresh_w2);
      b_used->UpdateOneIter(i, used);
    }

    HostDeviceVector<float> pred_ref, pred_used;
    b_ref->Predict(fresh_w2, false, &pred_ref, 0, 0);
    b_used->Predict(used, false, &pred_used, 0, 0);
    ASSERT_EQ(pred_used.HostVector(), pred_ref.HostVector());
  });
}

TEST(Approx, QuantileDMatrixRejected) {
  auto qdm = RandomDataGenerator{128, 5, 0.0f}.Bins(16).GenerateQuantileDMatrix(true);
  auto learner = std::unique_ptr<Learner>{Learner::Create({qdm})};
  learner->Configure(
      {{"tree_method", "approx"}, {"objective", "reg:squarederror"}, {"max_bin", "16"}});
  learner->Configure();
  ASSERT_THAT([&] { learner->UpdateOneIter(0, qdm); },
              GMockThrow("Only the `hist` tree method can use the `QuantileDMatrix`."));
}
}  // namespace xgboost::tree
