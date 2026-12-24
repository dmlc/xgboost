/**
 * Copyright 2019-2026, XGBoost contributors
 */
#include <gtest/gtest.h>
#include <xgboost/context.h>
#include <xgboost/host_device_vector.h>  // for HostDeviceVector
#include <xgboost/json.h>                // for Json, Object
#include <xgboost/learner.h>             // for Learner

#include <algorithm>  // for fill
#include <limits>     // for numeric_limits
#include <memory>     // for shared_ptr
#include <optional>   // for optional
#include <string>     // for string

#include "../../../src/data/proxy_dmatrix.h"  // for DMatrixProxy
#include "../../../src/gbm/gbtree.h"
#include "../filesystem.h"  // TemporaryDirectory
#include "../helpers.h"
#include "xgboost/base.h"

namespace xgboost {
TEST(GBTree, SelectTreeMethod) {
  size_t constexpr kCols = 10;

  Context ctx;
  LearnerModelState mparam{MakeMP(kCols, .5, 1)};

  std::unique_ptr<GradientBooster> p_gbm{GradientBooster::Create("gbtree", &ctx, &mparam)};
  auto& gbtree = dynamic_cast<gbm::GBTree&>(*p_gbm);

  // Test if `tree_method` can be set
  Args args{{"tree_method", "approx"}};
  gbtree.Configure({args.cbegin(), args.cend()});

  gbtree.Configure(args);
  auto const& tparam = gbtree.GetTrainParam();
  gbtree.Configure({{"tree_method", "approx"}});
  ASSERT_EQ(tparam.updater_seq, "grow_histmaker");
  gbtree.Configure({{"tree_method", "exact"}});
  ASSERT_EQ(tparam.updater_seq, "grow_colmaker,prune");
  gbtree.Configure({{"tree_method", "hist"}});
  ASSERT_EQ(tparam.updater_seq, "grow_quantile_histmaker");
  gbtree.Configure({{"booster", "dart"}, {"tree_method", "hist"}});
  ASSERT_EQ(tparam.updater_seq, "grow_quantile_histmaker");

#ifdef XGBOOST_USE_CUDA
  ctx.UpdateAllowUnknown(Args{{"device", "cuda"}});
  gbtree.Configure({{"tree_method", "hist"}});
  ASSERT_EQ(tparam.updater_seq, "grow_gpu_hist");
  gbtree.Configure({{"booster", "dart"}, {"tree_method", "hist"}});
  ASSERT_EQ(tparam.updater_seq, "grow_gpu_hist");
#endif  // XGBOOST_USE_CUDA
}

TEST(GBTree, PredictionCache) {
  size_t constexpr kRows = 100, kCols = 10;
  Context ctx;
  LearnerModelState mparam{MakeMP(kCols, .5, 1)};

  std::unique_ptr<GradientBooster> p_gbm{GradientBooster::Create("gbtree", &ctx, &mparam)};
  auto& gbtree = dynamic_cast<gbm::GBTree&>(*p_gbm);

  gbtree.Configure({{"tree_method", "hist"}});
  auto p_m = RandomDataGenerator{kRows, kCols, 0}.GenerateDMatrix();

  GradientContainer gpair = GenerateRandomGradients(&ctx, kRows, 1);

  HostDeviceVector<float> out_predictions;
  gbtree.DoBoost(p_m, &gpair, nullptr);

  ASSERT_EQ(gbtree.PredictBatch(p_m, &out_predictions, false, 0, 0),
            (std::vector<bst_ulong>{kRows, 1}));
  ASSERT_EQ(1, gbtree.PredictionCache(p_m.get()).version);
  ASSERT_EQ(out_predictions.Size(), kRows);
  std::vector<float> first_iter = out_predictions.HostVector();
  // Add 1 more boosted round
  gbtree.DoBoost(p_m, &gpair, nullptr);
  ASSERT_EQ(gbtree.PredictBatch(p_m, &out_predictions, false, 0, 0),
            (std::vector<bst_ulong>{kRows, 1}));
  ASSERT_EQ(2, gbtree.PredictionCache(p_m.get()).version);
  // Update the cache for all rounds
  ASSERT_EQ(gbtree.PredictBatch(p_m, &out_predictions, false, 1, 2),
            (std::vector<bst_ulong>{kRows, 1}));
  ASSERT_EQ(0, gbtree.PredictionCache(p_m.get()).version);
  ASSERT_EQ(gbtree.PredictBatch(p_m, &out_predictions, false, 0, 0),
            (std::vector<bst_ulong>{kRows, 1}));
  ASSERT_EQ(2, gbtree.PredictionCache(p_m.get()).version);

  gbtree.DoBoost(p_m, &gpair, nullptr);
  // drop the cache.
  ASSERT_EQ(gbtree.PredictBatch(p_m, &out_predictions, false, 1, 2),
            (std::vector<bst_ulong>{kRows, 1}));
  ASSERT_EQ(0, gbtree.PredictionCache(p_m.get()).version);
  // half open set [1, 3)
  ASSERT_EQ(gbtree.PredictBatch(p_m, &out_predictions, false, 1, 3),
            (std::vector<bst_ulong>{kRows, 1}));
  ASSERT_EQ(0, gbtree.PredictionCache(p_m.get()).version);
  // iteration end
  ASSERT_EQ(gbtree.PredictBatch(p_m, &out_predictions, false, 0, 2),
            (std::vector<bst_ulong>{kRows, 1}));
  ASSERT_EQ(2, gbtree.PredictionCache(p_m.get()).version);
  // restart the cache when end iteration is smaller than cache version
  ASSERT_EQ(gbtree.PredictBatch(p_m, &out_predictions, false, 0, 1),
            (std::vector<bst_ulong>{kRows, 1}));
  ASSERT_EQ(1, gbtree.PredictionCache(p_m.get()).version);
  ASSERT_EQ(out_predictions.HostVector(), first_iter);
}

namespace {
void TestPredictionCacheWithBaseMargin(Context const* ctx) {
  size_t constexpr kRows = 64, kCols = 4;
  LearnerModelState mparam{MakeMP(kCols, .5, 1, ctx->Device())};

  std::unique_ptr<GradientBooster> p_gbm{GradientBooster::Create("gbtree", ctx, &mparam)};
  auto& gbtree = dynamic_cast<gbm::GBTree&>(*p_gbm);
  gbtree.Configure({{"tree_method", "hist"}});
  auto p_m = RandomDataGenerator{kRows, kCols, 0}.Device(ctx->Device()).GenerateDMatrix();
  GradientContainer gpair = GenerateRandomGradients(ctx, kRows, 1);

  auto set_margin = [&](float v) {
    p_m->Info().base_margin_.Reshape(kRows, 1);
    p_m->Info().base_margin_.Data()->HostVector().assign(kRows, v);
  };
  auto predict = [&] {
    HostDeviceVector<float> out;
    gbtree.PredictBatch(p_m, &out, false, 0, 0);
    return out.HostVector();
  };
  auto version = [&] {
    return gbtree.PredictionCache(p_m.get()).version;
  };
  auto expect_diff = [](std::vector<float> const& lhs, std::vector<float> const& rhs, float diff) {
    ASSERT_EQ(lhs.size(), rhs.size());
    for (std::size_t i = 0; i < lhs.size(); ++i) {
      ASSERT_NEAR(lhs[i] - rhs[i], diff, kRtEps);
    }
  };

  set_margin(1.0f);
  gbtree.DoBoost(p_m, &gpair, nullptr);
  gbtree.DoBoost(p_m, &gpair, nullptr);
  auto margin_1 = predict();
  // The cache is used with a base margin.
  ASSERT_EQ(version(), 2);
  ASSERT_EQ(predict(), margin_1);
  ASSERT_EQ(version(), 2);

  // Change the base margin in place.
  set_margin(2.0f);
  auto margin_2 = predict();
  ASSERT_EQ(version(), 2);
  expect_diff(margin_2, margin_1, 1.0f);

  // Remove the base margin, the base score is used instead.
  p_m->Info().base_margin_ = linalg::Matrix<float>{};
  auto no_margin = predict();
  ASSERT_EQ(version(), 2);
  expect_diff(no_margin, margin_1, -0.5f);

  // Restore the base margin.
  set_margin(1.0f);
  expect_diff(predict(), margin_1, 0.0f);

  // Change the base margin between two boosting rounds.
  gbtree.DoBoost(p_m, &gpair, nullptr);
  ASSERT_EQ(version(), 3);
  set_margin(2.0f);
  gbtree.DoBoost(p_m, &gpair, nullptr);
  auto margin_2_after = predict();
  ASSERT_EQ(version(), 4);
  set_margin(1.0f);
  auto margin_1_after = predict();
  ASSERT_EQ(version(), 4);
  expect_diff(margin_2_after, margin_1_after, 1.0f);
}
}  // anonymous namespace

TEST(GBTree, PredictionCacheWithBaseMargin) {
  Context ctx;
  TestPredictionCacheWithBaseMargin(&ctx);
}

#if defined(XGBOOST_USE_CUDA)
TEST(GBTree, PredictionCacheWithBaseMarginCUDA) {
  auto ctx = MakeCUDACtx(0);
  TestPredictionCacheWithBaseMargin(&ctx);
}
#endif  // defined(XGBOOST_USE_CUDA)

TEST(GBTree, PredictionCacheBoostWithoutPrediction) {
  // Boost with custom gradient when the cache does not have all the existing trees.
  size_t constexpr kRows = 16, kCols = 4;
  Context ctx;
  LearnerModelState mparam{MakeMP(kCols, .5, 1)};

  std::unique_ptr<GradientBooster> p_gbm{GradientBooster::Create("gbtree", &ctx, &mparam)};
  auto& gbtree = dynamic_cast<gbm::GBTree&>(*p_gbm);
  gbtree.Configure({{"tree_method", "hist"}});
  auto p_m = RandomDataGenerator{kRows, kCols, 0}.GenerateDMatrix();

  auto boost = [&](std::shared_ptr<DMatrix> p_fmat) {
    auto gpair = GenerateRandomGradients(&ctx, kRows, 1);
    gbtree.DoBoost(p_fmat, &gpair, nullptr);
  };
  auto check = [&](std::shared_ptr<DMatrix> p_fmat) {
    HostDeviceVector<float> cached, fresh;
    gbtree.PredictBatch(p_fmat, &cached, false, 0, 0);
    gbtree.PredictBatch(RandomDataGenerator{kRows, kCols, 0}.GenerateDMatrix(), &fresh, false, 0,
                        0);
    ASSERT_EQ(cached.ConstHostVector(), fresh.ConstHostVector());
  };

  for (std::size_t i = 0; i < 4; ++i) {
    boost(p_m);
  }
  check(p_m);

  // The cache has a part of the trees.
  HostDeviceVector<float> out;
  gbtree.PredictBatch(p_m, &out, false, 0, 2);
  boost(p_m);
  check(p_m);

  // The cache has the output of a slice.
  gbtree.PredictBatch(p_m, &out, false, 1, 3);
  boost(p_m);
  check(p_m);

  // A DMatrix without a cache.
  auto p_other = RandomDataGenerator{kRows, kCols, 0}.GenerateDMatrix();
  boost(p_other);
  check(p_other);
}

TEST(GBTree, WrongUpdater) {
  size_t constexpr kRows = 17;
  size_t constexpr kCols = 15;

  auto p_dmat = RandomDataGenerator(kRows, kCols, 0).GenerateDMatrix();

  p_dmat->Info().labels.Reshape(kRows);

  auto learner = std::unique_ptr<Learner>(Learner::Create({p_dmat}));
  // Hist can not be used for updating tree.
  learner->Configure(Args{{"tree_method", "hist"}, {"process_type", "update"}});
  ASSERT_THROW(learner->UpdateOneIter(0, p_dmat), dmlc::Error);
  // Prune can not be used for learning new tree.
  ASSERT_THROW(learner->Configure(Args{{"tree_method", "prune"}, {"process_type", "default"}}),
               dmlc::Error);
}

#ifdef XGBOOST_USE_CUDA
TEST(GBTree, TrainingPredictionDevice) {
  // Ordinary training updates predictions from leaf positions without copying raw data.
  // Resuming training uses the configured device to predict the existing model.
  std::size_t constexpr kRows = 17, kCols = 15;

  auto p_dmat = RandomDataGenerator(kRows, kCols, 0).GenerateDMatrix();

  auto const& data = (*(p_dmat->GetBatches<SparsePage>().begin())).data;
  p_dmat->Info().labels.Reshape(kRows);

  auto learner = std::unique_ptr<Learner>(Learner::Create({p_dmat}));
  learner->Configure(Args{{"tree_method", "hist"}, {"device", "cuda"}});
  for (size_t i = 0; i < 4; ++i) {
    learner->UpdateOneIter(i, p_dmat);
  }
  ASSERT_TRUE(data.HostCanWrite());

  common::TemporaryDirectory tempdir;
  const std::string fname = tempdir.Str() + "/model_param.bst";
  {
    std::unique_ptr<dmlc::Stream> fo(dmlc::Stream::Create(fname.c_str(), "w"));
    learner->Save(fo.get());
  }
  // a new learner
  learner = std::unique_ptr<Learner>(Learner::Create({p_dmat}));
  {
    std::unique_ptr<dmlc::Stream> fi(dmlc::Stream::Create(fname.c_str(), "r"));
    learner->Load(fi.get());
  }
  learner->Configure(Args{{"tree_method", "hist"}, {"device", "cuda"}});
  for (size_t i = 0; i < 4; ++i) {
    learner->UpdateOneIter(i, p_dmat);
  }
  ASSERT_FALSE(data.HostCanWrite());
  ASSERT_TRUE(data.DeviceCanRead());

  // another new learner
  learner = std::unique_ptr<Learner>(Learner::Create({p_dmat}));
  learner->Configure(Args{{"tree_method", "hist"}, {"device", "cuda"}});
  for (size_t i = 0; i < 4; ++i) {
    learner->UpdateOneIter(i, p_dmat);
  }
  // data is not pulled back into host
  ASSERT_FALSE(data.HostCanWrite());
}

TEST(GBTree, ChooseTreeMethod) {
  bst_idx_t n_samples{128};
  bst_feature_t n_features{64};
  auto Xy = RandomDataGenerator{n_samples, n_features, 0.5f}.GenerateDMatrix(true);

  auto with_update = [&](std::optional<std::string> device,
                         std::optional<std::string> tree_method) {
    auto learner = std::unique_ptr<Learner>(Learner::Create({Xy}));
    if (tree_method.has_value()) {
      learner->Configure({{"tree_method", tree_method.value()}});
    }
    if (device.has_value()) {
      auto const& d = device.value();
      learner->Configure({{"device", d}});
    }
    learner->Configure();
    for (std::int32_t i = 0; i < 3; ++i) {
      learner->UpdateOneIter(0, Xy);
    }
    Json config{Object{}};
    learner->SaveConfig(&config);
    auto updater = config["learner"]["gradient_booster"]["updater"];
    CHECK(!IsA<Null>(updater));
    return updater;
  };

  auto with_boost = [&](std::optional<std::string> device, std::optional<std::string> tree_method) {
    auto learner = std::unique_ptr<Learner>(Learner::Create({Xy}));
    if (tree_method.has_value()) {
      learner->Configure({{"tree_method", tree_method.value()}});
    }
    if (device.has_value()) {
      auto const& d = device.value();
      learner->Configure({{"device", d}});
    }
    learner->Configure();
    Context ctx;
    for (std::int32_t i = 0; i < 3; ++i) {
      GradientContainer gpair = GenerateRandomGradients(&ctx, Xy->Info().num_row_, 1);
      learner->BoostOneIter(0, Xy, &gpair);
    }

    Json config{Object{}};
    learner->SaveConfig(&config);
    auto updater = config["learner"]["gradient_booster"]["updater"];
    return updater;
  };

  // |        | hist    | approx | exact | NA  |
  // |--------+---------+--------+-------+-----|
  // | CUDA:0 | GPU     | GPU    | Err   | GPU |
  // | CPU    | CPU     | GPU    | CPU   | CPU |
  // |--------+---------+--------+-------+-----|
  // | NA     | CPU     | CPU    | CPU   | CPU |
  //
  // - CPU: Run on CPU.
  // - GPU: Run on CUDA.
  // - Err: Not feasible.
  // - NA:  Parameter is not specified.
  std::map<std::pair<std::optional<std::string>, std::optional<std::string>>, std::string>
      expectation{
          // hist
          {{"hist", "cpu"}, "grow_quantile_histmaker"},
          {{"hist", "cuda"}, "grow_gpu_hist"},
          {{"hist", "cuda:0"}, "grow_gpu_hist"},
          {{"hist", std::nullopt}, "grow_quantile_histmaker"},
          // approx
          {{"approx", "cpu"}, "grow_histmaker"},
          {{"approx", "cuda"}, "grow_gpu_approx"},
          {{"approx", "cuda:0"}, "grow_gpu_approx"},
          {{"approx", std::nullopt}, "grow_histmaker"},
          // exact
          {{"exact", "cpu"}, "grow_colmaker,prune"},
          {{"exact", "cuda"}, "err"},
          {{"exact", "cuda:0"}, "err"},
          {{"exact", std::nullopt}, "grow_colmaker,prune"},
          // NA
          {{std::nullopt, "cpu"}, "grow_quantile_histmaker"},
          {{std::nullopt, "cuda"}, "grow_gpu_hist"},
          {{std::nullopt, "cuda:0"}, "grow_gpu_hist"},
          {{std::nullopt, std::nullopt}, "grow_quantile_histmaker"},
      };

  auto run_test = [&](auto fn) {
    for (auto const& kv : expectation) {
      auto device = kv.first.second;
      auto tm = kv.first.first;

      if (kv.second == "err") {
        ASSERT_THROW(
            { fn(device, tm); }, dmlc::Error)
            << " device:" << device.value_or("NA") << " tm:" << tm.value_or("NA");
        continue;
      }
      auto up = fn(device, tm);
      auto ups = get<Array const>(up);
      auto exp_names = common::Split(kv.second, ',');
      ASSERT_EQ(exp_names.size(), ups.size());
      for (std::size_t i = 0; i < exp_names.size(); ++i) {
        ASSERT_EQ(get<String const>(ups[i]["name"]), exp_names[i])
            << " device:" << device.value_or("NA") << " tm:" << tm.value_or("NA");
      }
    }
  };

  run_test(with_update);
  run_test(with_boost);
}
#endif  // XGBOOST_USE_CUDA

// Some other parts of test are in `Tree.JsonIO'.
TEST(GBTree, JsonIO) {
  size_t constexpr kRows = 16, kCols = 16;

  Context ctx;
  LearnerModelState mparam{MakeMP(kCols, .5, 1)};

  std::unique_ptr<GradientBooster> gbm{
      CreateTrainedGBM("gbtree", Args{{"tree_method", "exact"}, {"default_direction", "left"}},
                       kRows, kCols, &mparam, &ctx)};

  Json model{Object()};
  model["model"] = Object();
  auto j_model = model["model"];

  model["config"] = Object();
  auto j_config = model["config"];

  gbm->SaveModel(&j_model);
  gbm->SaveConfig(&j_config);

  std::string model_str;
  Json::Dump(model, &model_str);

  model = Json::Load({model_str.c_str(), model_str.size()});
  j_model = model["model"];
  j_config = model["config"];
  ASSERT_EQ(get<String>(j_model["name"]), "gbtree");

  auto gbtree_model = j_model["model"];
  ASSERT_EQ(get<Array>(gbtree_model["trees"]).size(), 1ul);
  ASSERT_EQ(get<Integer>(get<Object>(get<Array>(gbtree_model["trees"]).front()).at("id")), 0);
  ASSERT_EQ(get<Array>(gbtree_model["tree_info"]).size(), 1ul);
  auto j_train_param = j_config["gbtree_model_param"];
  ASSERT_EQ(get<String>(j_train_param["num_parallel_tree"]), "1");

  auto check_config = [](Json j_up_config) {
    auto colmaker = get<Array const>(j_up_config).front();
    auto pruner = get<Array const>(j_up_config).back();
    ASSERT_EQ(get<String const>(colmaker["name"]), "grow_colmaker");
    ASSERT_EQ(get<String const>(pruner["name"]), "prune");
    ASSERT_EQ(get<String const>(colmaker["colmaker_train_param"]["default_direction"]), "left");
  };
  check_config(j_config["updater"]);

  std::unique_ptr<GradientBooster> loaded(gbm::GBTree::Create("gbtree", &ctx, &mparam));
  loaded->LoadModel(j_model);
  loaded->LoadConfig(j_config);

  // roundtrip test
  Json j_config_rt{Object{}};
  loaded->SaveConfig(&j_config_rt);
  check_config(j_config_rt["updater"]);
}

TEST(Dart, JsonIO) {
  size_t constexpr kRows = 16, kCols = 16;

  Context ctx;
  LearnerModelState mparam{MakeMP(kCols, .5, 1)};

  std::unique_ptr<GradientBooster> gbm{
      CreateTrainedGBM("dart", Args{}, kRows, kCols, &mparam, &ctx)};

  Json model{Object()};
  model["model"] = Object();
  auto& j_model = model["model"];
  model["config"] = Object();

  auto& j_param = model["config"];

  gbm->SaveModel(&j_model);
  gbm->SaveConfig(&j_param);

  std::string model_str;
  Json::Dump(model, &model_str);

  model = Json::Load({model_str.c_str(), model_str.size()});

  ASSERT_EQ(get<String>(model["model"]["name"]), "gbtree") << model;
  ASSERT_EQ(get<String>(model["config"]["name"]), "gbtree");
}

TEST(GBTree, LoadLegacyDartJson) {
  size_t constexpr kRows = 16, kCols = 16;

  Context ctx;
  LearnerModelState mparam{MakeMP(kCols, .5, 1)};

  std::unique_ptr<GradientBooster> gbm{
      CreateTrainedGBM("gbtree", Args{{"rate_drop", "0.5"}}, kRows, kCols, &mparam, &ctx)};

  Json model{Object{}};
  Json config{Object{}};
  gbm->SaveModel(&model);
  gbm->SaveConfig(&config);

  Json legacy_model{Object{}};
  legacy_model["name"] = String{"dart"};
  legacy_model["gbtree"] = model;
  legacy_model["weight_drop"] = model["model"]["weight_drop"];
  get<Object>(legacy_model["gbtree"]["model"]).erase("weight_drop");

  Json legacy_config{Object{}};
  legacy_config["name"] = String{"dart"};
  legacy_config["gbtree"] = config;
  legacy_config["dart_train_param"] = config["dart_train_param"];
  get<Object>(legacy_config["gbtree"]).erase("dart_train_param");

  std::unique_ptr<GradientBooster> loaded{GradientBooster::Create("dart", &ctx, &mparam)};
  loaded->LoadModel(legacy_model);
  loaded->LoadConfig(legacy_config);

  Json canonical_model{Object{}};
  Json canonical_config{Object{}};
  loaded->SaveModel(&canonical_model);
  loaded->SaveConfig(&canonical_config);

  ASSERT_EQ(get<String>(canonical_model["name"]), "gbtree");
  ASSERT_EQ(get<String>(canonical_config["name"]), "gbtree");
  ASSERT_NE(get<Array>(canonical_model["model"]["weight_drop"]).size(), 0ul);
  ASSERT_TRUE(IsA<Object>(canonical_config["dart_train_param"]));
}

TEST(GBTree, DropoutJsonIO) {
  size_t constexpr kRows = 16, kCols = 16;

  Context ctx;
  LearnerModelState mparam{MakeMP(kCols, .5, 1)};

  std::unique_ptr<GradientBooster> gbm{
      CreateTrainedGBM("gbtree", Args{{"rate_drop", "0.5"}}, kRows, kCols, &mparam, &ctx)};

  Json model{Object()};
  model["model"] = Object();
  auto& j_model = model["model"];
  model["config"] = Object();
  auto& j_param = model["config"];

  gbm->SaveModel(&j_model);
  gbm->SaveConfig(&j_param);

  ASSERT_EQ(get<String>(model["model"]["name"]), "gbtree") << model;
  ASSERT_EQ(get<String>(model["config"]["name"]), "gbtree");
  ASSERT_NE(get<Array>(model["model"]["model"]["weight_drop"]).size(), 0ul);
  ASSERT_TRUE(IsA<Object>(model["config"]["dart_train_param"]));

  std::string malformed_str = Json::Dump(j_model);
  auto malformed_model = Json::Load(StringView{malformed_str});
  auto n_trees = get<Array const>(malformed_model["model"]["trees"]).size();
  std::vector<Json> wrong_weights(n_trees + 1);
  for (auto& weight : wrong_weights) {
    weight = Number{1.0};
  }
  malformed_model["model"]["weight_drop"] = Array{std::move(wrong_weights)};
  std::unique_ptr<GradientBooster> invalid{GradientBooster::Create("gbtree", &ctx, &mparam)};
  EXPECT_ANY_THROW(invalid->LoadModel(malformed_model));

  auto legacy_model = j_model;
  legacy_model["weight_drop"] = legacy_model["model"]["weight_drop"];
  get<Object>(legacy_model["model"]).erase("weight_drop");
  std::unique_ptr<GradientBooster> loaded{GradientBooster::Create("gbtree", &ctx, &mparam)};
  loaded->LoadModel(legacy_model);
  Json canonical_model{Object{}};
  loaded->SaveModel(&canonical_model);
  ASSERT_NE(get<Array>(canonical_model["model"]["weight_drop"]).size(), 0ul);
}

namespace {
class Dart : public testing::TestWithParam<char const*> {
 public:
  void Run(std::string device) {
    size_t constexpr kRows = 16, kCols = 10;

    HostDeviceVector<float> data;
    Context ctx;
    if (device == "GPU") {
      ctx = MakeCUDACtx(0);
    }
    auto rng = RandomDataGenerator(kRows, kCols, 0).Device(ctx.Device());
    auto array_str = rng.GenerateArrayInterface(&data);
    auto p_mat = GetDMatrixFromData(data.HostVector(), kRows, kCols);

    std::vector<bst_float> labels(kRows);
    for (size_t i = 0; i < kRows; ++i) {
      labels[i] = i % 2;
    }
    p_mat->SetInfo("label", Make1dInterfaceTest(labels.data(), kRows));

    auto learner = std::unique_ptr<Learner>(Learner::Create({p_mat}));
    learner->Configure({{"booster", "dart"}});
    learner->Configure({{"rate_drop", "0.5"}});
    learner->Configure();

    for (size_t i = 0; i < 16; ++i) {
      learner->UpdateOneIter(i, p_mat);
    }
    learner->Configure({{"device", ctx.DeviceName()}});

    HostDeviceVector<float> predts_training;
    learner->Predict(p_mat, false, &predts_training, 0, 0, true);

    HostDeviceVector<float>* inplace_predts;
    std::shared_ptr<data::DMatrixProxy> x{new data::DMatrixProxy{}};
    if (ctx.IsCUDA()) {
      x->SetCudaArray(array_str.c_str());
    } else {
      x->SetArray(array_str.c_str());
    }
    learner->InplacePredict(x, PredictionType::kValue, std::numeric_limits<float>::quiet_NaN(),
                            &inplace_predts, 0, 0);
    CHECK(inplace_predts);

    HostDeviceVector<float> predts_inference;
    learner->Predict(p_mat, false, &predts_inference, 0, 0, false);

    auto const& h_predts_training = predts_training.ConstHostVector();
    auto const& h_predts_inference = predts_inference.ConstHostVector();
    auto const& h_inplace_predts = inplace_predts->HostVector();
    ASSERT_EQ(h_predts_training.size(), h_predts_inference.size());
    ASSERT_EQ(h_inplace_predts.size(), h_predts_inference.size());
    for (size_t i = 0; i < predts_inference.Size(); ++i) {
      // Inference doesn't drop tree.
      ASSERT_GT(std::abs(h_predts_training[i] - h_predts_inference[i]), kRtEps * 10);
      // Inplace prediction is inference.
      ASSERT_LT(h_inplace_predts[i] - h_predts_inference[i], kRtEps / 10);
    }
  }
};
}  // anonymous namespace

TEST_P(Dart, Prediction) { this->Run(GetParam()); }

#if defined(XGBOOST_USE_CUDA)
INSTANTIATE_TEST_SUITE_P(PredictorTypes, Dart, testing::Values("CPU", "GPU"));
#else
INSTANTIATE_TEST_SUITE_P(PredictorTypes, Dart, testing::Values("CPU"));
#endif  // defined(XGBOOST_USE_CUDA)

std::pair<Json, Json> TestModelSlice(std::string booster) {
  size_t constexpr kRows = 1000, kCols = 100, kForest = 2, kClasses = 3;
  auto m = RandomDataGenerator{kRows, kCols, 0}.Classes(kClasses).GenerateDMatrix(true);

  int32_t kIters = 10;
  std::unique_ptr<Learner> learner{Learner::Create({m})};
  Args args{{"booster", booster},
            {"tree_method", "hist"},
            {"num_parallel_tree", std::to_string(kForest)},
            {"num_class", std::to_string(kClasses)},
            {"subsample", "0.5"},
            {"max_depth", "2"}};
  if (booster == "dart") {
    args.emplace_back("rate_drop", "0.5");
  }
  learner->Configure(args);

  for (auto i = 0; i < kIters; ++i) {
    learner->UpdateOneIter(i, m);
  }

  Json model{Object()};
  Json config{Object()};
  learner->SaveModel(&model);
  learner->SaveConfig(&config);
  bool out_of_bound = false;

  size_t constexpr kSliceStart = 2, kSliceEnd = 8, kStep = 3;
  std::unique_ptr<Learner> sliced{learner->Slice(kSliceStart, kSliceEnd, kStep, &out_of_bound)};
  Json sliced_model{Object()};
  sliced->SaveModel(&sliced_model);

  auto get_gbtree = [](Json const& model) -> Json const& {
    auto const& booster = model["learner"]["gradient_booster"];
    auto const& obj = get<Object const>(booster);
    auto it = obj.find("model");
    if (it != obj.cend() && IsA<Object>(it->second)) {
      return booster;
    }
    return obj.at("gbtree");
  };

  auto get_gbtree_config = [](Json& model) -> Json& {
    auto& booster = model["learner"]["gradient_booster"];
    auto& obj = get<Object>(booster);
    auto it = obj.find("gbtree_model_param");
    if (it != obj.cend() && IsA<Object>(it->second)) {
      return booster;
    }
    return obj.at("gbtree");
  };

  auto get_shape = [&](Json const& model) {
    auto const& gbtree = get_gbtree(model);
    return get<Object const>(gbtree["model"]["gbtree_model_param"]);
  };

  auto const& model_shape = get_shape(sliced_model);
  CHECK_EQ(get<String const>(model_shape.at("num_trees")), std::to_string(2 * kClasses * kForest));

  Json sliced_config{Object()};
  sliced->SaveConfig(&sliced_config);
  // Only num trees is changed
  auto& gradient_booster = get_gbtree_config(sliced_config);
  gradient_booster["gbtree_model_param"]["num_trees"] = String("60");
  CHECK_EQ(sliced_config, config);

  auto get_trees = [&](Json const& model) {
    auto const& gbtree = get_gbtree(model);
    return get<Array const>(gbtree["model"]["trees"]);
  };

  auto get_info = [&](Json const& model) {
    auto const& gbtree = get_gbtree(model);
    return get<Array const>(gbtree["model"]["tree_info"]);
  };

  auto const& sliced_trees = get_trees(sliced_model);
  CHECK_EQ(sliced_trees.size(), 2 * kClasses * kForest);

  auto constexpr kLayerSize = kClasses * kForest;
  auto const& sliced_info = get_info(sliced_model);

  for (size_t layer = 0; layer < 2; ++layer) {
    for (size_t j = 0; j < kClasses; ++j) {
      for (size_t k = 0; k < kForest; ++k) {
        auto idx = layer * kLayerSize + j * kForest + k;
        auto const& group = get<Integer const>(sliced_info.at(idx));
        CHECK_EQ(static_cast<size_t>(group), j);
      }
    }
  }

  auto const& trees = get_trees(model);

  // Sliced layers are [2, 5]
  auto begin = kLayerSize * kSliceStart;
  auto end = begin + kLayerSize;
  auto j = 0;
  for (size_t i = begin; i < end; ++i) {
    Json tree = trees[i];
    tree["id"] = Integer(0);  // id is different, we set it to 0 to allow comparison.
    auto sliced_tree = sliced_trees[j];
    sliced_tree["id"] = Integer(0);
    CHECK_EQ(tree, sliced_tree);
    j++;
  }

  begin = kLayerSize * (kSliceStart + kStep);
  end = begin + kLayerSize;
  for (size_t i = begin; i < end; ++i) {
    Json tree = trees[i];
    tree["id"] = Integer(0);
    auto sliced_tree = sliced_trees[j];
    sliced_tree["id"] = Integer(0);
    CHECK_EQ(tree, sliced_tree);
    j++;
  }

  // CHECK sliced model doesn't have dependency on the old one
  learner.reset();
  CHECK_EQ(sliced->GetNumFeature(), kCols);

  return std::make_pair(model, sliced_model);
}

TEST(GBTree, Slice) { TestModelSlice("gbtree"); }

TEST(Dart, Slice) {
  auto [model, sliced_model] = TestModelSlice("dart");
  auto const& weights =
      get<Array const>(model["learner"]["gradient_booster"]["model"]["weight_drop"]);
  auto const& trees = get<Array const>(model["learner"]["gradient_booster"]["model"]["trees"]);
  ASSERT_EQ(weights.size(), trees.size());
}

TEST(GBTree, FeatureScore) {
  size_t n_samples = 1000, n_features = 10, n_classes = 4;
  auto m = RandomDataGenerator{n_samples, n_features, 0.5}.Classes(n_classes).GenerateDMatrix(true);

  std::unique_ptr<Learner> learner{Learner::Create({m})};
  learner->Configure({{"num_class", std::to_string(n_classes)}});

  learner->Configure();
  for (size_t i = 0; i < 2; ++i) {
    learner->UpdateOneIter(i, m);
  }

  std::vector<bst_feature_t> features_weight;
  std::vector<float> scores_weight;
  learner->CalcFeatureScore("weight", {}, &features_weight, &scores_weight);
  ASSERT_EQ(features_weight.size(), scores_weight.size());
  ASSERT_LE(features_weight.size(), learner->GetNumFeature());
  ASSERT_TRUE(std::is_sorted(features_weight.begin(), features_weight.end()));

  auto test_eq = [&learner, &scores_weight](std::string type) {
    std::vector<bst_feature_t> features;
    std::vector<float> scores;
    learner->CalcFeatureScore(type, {}, &features, &scores);

    std::vector<bst_feature_t> features_total;
    std::vector<float> scores_total;
    learner->CalcFeatureScore("total_" + type, {}, &features_total, &scores_total);

    for (size_t i = 0; i < scores_weight.size(); ++i) {
      ASSERT_LE(RelError(scores_total[i] / scores[i], scores_weight[i]), kRtEps);
    }
  };

  test_eq("gain");
  test_eq("cover");
}

TEST(GBTree, PredictRange) {
  size_t n_samples = 1000, n_features = 10, n_classes = 4;
  auto m = RandomDataGenerator{n_samples, n_features, 0.5}.Classes(n_classes).GenerateDMatrix(true);

  std::unique_ptr<Learner> learner{Learner::Create({m})};
  learner->Configure({{"num_class", std::to_string(n_classes)}});

  learner->Configure();
  for (size_t i = 0; i < 2; ++i) {
    learner->UpdateOneIter(i, m);
  }
  HostDeviceVector<float> out_predt;
  ASSERT_THROW(learner->Predict(m, false, &out_predt, 0, 3), dmlc::Error);

  auto m_1 =
      RandomDataGenerator{n_samples, n_features, 0.5}.Classes(n_classes).GenerateDMatrix(true);
  HostDeviceVector<float> out_predt_full;
  learner->Predict(m_1, false, &out_predt_full, 0, 0);
  ASSERT_TRUE(std::equal(out_predt.HostVector().begin(), out_predt.HostVector().end(),
                         out_predt_full.HostVector().begin()));

  {
    // inplace predict
    HostDeviceVector<float> raw_storage;
    auto raw = RandomDataGenerator{n_samples, n_features, 0.5}.GenerateArrayInterface(&raw_storage);
    std::shared_ptr<data::DMatrixProxy> x{new data::DMatrixProxy{}};
    x->SetArray(raw.data());

    HostDeviceVector<float>* out_predt;
    learner->InplacePredict(x, PredictionType::kValue, std::numeric_limits<float>::quiet_NaN(),
                            &out_predt, 0, 2);
    auto h_out_predt = out_predt->HostVector();
    learner->InplacePredict(x, PredictionType::kValue, std::numeric_limits<float>::quiet_NaN(),
                            &out_predt, 0, 0);
    auto h_out_predt_full = out_predt->HostVector();

    ASSERT_TRUE(std::equal(h_out_predt.begin(), h_out_predt.end(), h_out_predt_full.begin()));
    // Out of range.
    ASSERT_THROW(learner->InplacePredict(x, PredictionType::kValue,
                                         std::numeric_limits<float>::quiet_NaN(), &out_predt, 0, 3),
                 dmlc::Error);
  }
}

TEST(GBTree, InplacePredictionError) {
  std::size_t n_samples{2048}, n_features{32};

  auto test_ext_err = [&](std::string booster, Context const* ctx) {
    std::shared_ptr<DMatrix> p_fmat =
        RandomDataGenerator{n_samples, n_features, 0.5f}.Batches(2).GenerateSparsePageDMatrix(
            "cache", true);
    std::unique_ptr<Learner> learner{Learner::Create({p_fmat})};
    learner->Configure(Args{{"booster", booster}, {"device", ctx->DeviceName()}});
    learner->Configure();
    for (std::int32_t i = 0; i < 3; ++i) {
      learner->UpdateOneIter(i, p_fmat);
    }
    HostDeviceVector<float>* out_predt;
    ASSERT_THROW(
        {
          learner->InplacePredict(p_fmat, PredictionType::kValue,
                                  std::numeric_limits<float>::quiet_NaN(), &out_predt, 0, 0);
        },
        dmlc::Error);
  };

  {
    Context ctx;
    test_ext_err("gbtree", &ctx);
    test_ext_err("dart", &ctx);
  }

#if defined(XGBOOST_USE_CUDA)
  {
    auto ctx = MakeCUDACtx(0);
    test_ext_err("gbtree", &ctx);
    test_ext_err("dart", &ctx);
  }
#endif  // defined(XGBOOST_USE_CUDA)

  auto test_qdm_err = [&](std::string booster, Context const* ctx) {
    std::shared_ptr<DMatrix> p_fmat;
    bst_bin_t max_bins = 16;
    auto rng =
        RandomDataGenerator{n_samples, n_features, 0.5f}.Device(ctx->Device()).Bins(max_bins);
    if (ctx->IsCPU()) {
      p_fmat = rng.GenerateQuantileDMatrix(true);
    } else {
#if defined(XGBOOST_USE_CUDA)
      p_fmat = rng.Device(ctx->Device()).GenerateQuantileDMatrix(true);
#else
      CHECK(p_fmat);
#endif  // defined(XGBOOST_USE_CUDA)
    }
    std::unique_ptr<Learner> learner{Learner::Create({p_fmat})};
    learner->Configure(Args{{"booster", booster},
                            {"max_bin", std::to_string(max_bins)},
                            {"device", ctx->DeviceName()}});
    learner->Configure();
    for (std::int32_t i = 0; i < 3; ++i) {
      learner->UpdateOneIter(i, p_fmat);
    }
    HostDeviceVector<float>* out_predt;
    ASSERT_THROW(
        {
          learner->InplacePredict(p_fmat, PredictionType::kValue,
                                  std::numeric_limits<float>::quiet_NaN(), &out_predt, 0, 0);
        },
        dmlc::Error);
  };

  {
    Context ctx;
    test_qdm_err("gbtree", &ctx);
    test_qdm_err("dart", &ctx);
  }

#if defined(XGBOOST_USE_CUDA)
  {
    auto ctx = MakeCUDACtx(0);
    test_qdm_err("gbtree", &ctx);
    test_qdm_err("dart", &ctx);
  }
#endif  // defined(XGBOOST_USE_CUDA)
}
}  // namespace xgboost
