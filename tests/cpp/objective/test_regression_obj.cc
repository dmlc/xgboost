/**
 * Copyright 2017-2026, XGBoost contributors
 */
#include "test_regression_obj.h"

#include <gtest/gtest.h>
#include <xgboost/context.h>
#include <xgboost/json.h>
#include <xgboost/objective.h>
#include <xgboost/tree_model.h>  // for RegTree

#include <cmath>    // for hypot, sqrt
#include <limits>   // for numeric_limits
#include <memory>   // for unique_ptr
#include <utility>  // for pair

#include "../../../src/common/linalg_op.h"           // for begin, end
#include "../../../src/common/math.h"                // for SoftPlus
#include "../../../src/objective/pseudohuber_obj.h"  // for PseudoHuberGradient
#include "../../../src/tree/tree_view.h"             // for MultiTargetTreeView
#include "../helpers.h"
#include "../tree/test_multi_target_tree_model.h"  // for MakeMtTreeForTest
#include "test_objective_helpers.h"  // for MakePositionsForTest, MakeIotaLabelsForTest
#include "xgboost/base.h"
#include "xgboost/data.h"
#include "xgboost/linalg.h"
#include "xgboost/tree_model.h"  // for RegTree

namespace xgboost {
namespace {
void CheckProbaToMargin(std::unique_ptr<ObjFunction> const& obj, float in, float expect,
                        float abs_error = 1e-2f) {
  linalg::Vector<float> t{{in}, {1}, obj->Ctx()->Device()};
  obj->ProbToMargin(&t);
  ASSERT_NEAR(t(0), expect, abs_error);
}
}  // namespace

void TestLinearRegressionGPair(const Context* ctx) {
  std::string obj_name = "reg:squarederror";

  std::vector<std::pair<std::string, std::string>> args;
  std::unique_ptr<ObjFunction> obj{ObjFunction::Create(obj_name, ctx)};

  auto used = obj->Configure({{"scale_pos_weight", "2.0"}});
  EXPECT_EQ(used.count("scale_pos_weight"), 0);

  Json legacy_config{Object{}};
  legacy_config["name"] = String{"reg:squarederror"};
  legacy_config["reg_loss_param"] = Object{};
  legacy_config["reg_loss_param"]["scale_pos_weight"] = String{"2"};
  ASSERT_NO_THROW(obj->LoadConfig(legacy_config));
  auto config = CheckConfigReload(obj, obj_name);
  ASSERT_EQ(get<Object const>(config).size(), 1);
  // clang-format off
  CheckObjFunction(obj,
                   {0, 0.1f, 0.9f,   1,    0,  0.1f, 0.9f,  1},
                   {0,   0,   0,   0,    1,    1,    1, 1},
                   {1,   1,   1,   1,    1,    1,    1, 1},
                   {0, 0.1f, 0.9f, 1.0f, -1.0f, -0.9f, -0.1f, 0},
                   {1,   1,   1,   1,    1,    1,    1, 1});
  CheckObjFunction(obj,
                   {0, 0.1f, 0.9f,   1,    0,  0.1f, 0.9f,  1},
                   {0,   0,   0,   0,    1,    1,    1, 1},
                   {},  // empty weight
                   {0, 0.1f, 0.9f, 1.0f, -1.0f, -0.9f, -0.1f, 0},
                   {1,   1,   1,   1,    1,    1,    1, 1});
  // clang-format on
  ASSERT_NO_THROW({ [[maybe_unused]] auto _ = obj->DefaultEvalMetric(); });
}

namespace {
void CheckSquaredLogIntercept(ObjFunction const* obj) {
  auto ctx = obj->Ctx();
  MetaInfo info;
  info.num_row_ = 3;
  info.labels =
      linalg::Tensor<float, 2>{{0.0f, 3.0f, 3.0f, 3.0f, 15.0f, 3.0f}, {3, 2}, ctx->Device()};
  linalg::Vector<float> base_score;
  obj->InitEstimation(info, &base_score);
  ASSERT_EQ(base_score.Size(), 2);
  ASSERT_NEAR(base_score(0), 3.0f, kRtEps);
  ASSERT_NEAR(base_score(1), 3.0f, kRtEps);

  info.weights_ = HostDeviceVector<float>{{1.0f, 1.0f, 2.0f}, ctx->Device()};
  obj->InitEstimation(info, &base_score);
  ASSERT_NEAR(base_score(0), std::expm1(2.5f * std::log(2.0f)), kRtEps);
  ASSERT_NEAR(base_score(1), 3.0f, kRtEps);

  info.num_row_ = 1;
  info.labels =
      linalg::Tensor<float, 2>{{std::numeric_limits<float>::max()}, {1, 1}, ctx->Device()};
  info.weights_.HostVector().clear();
  obj->InitEstimation(info, &base_score);
  ASSERT_EQ(base_score(0), std::numeric_limits<float>::max());

  info.labels.HostView()(0, 0) = -1.0f;
  ASSERT_THAT([&] { obj->InitEstimation(info, &base_score); },
              GMockThrow("label must be greater than -1"));
}
}  // namespace

void TestSquaredLog(const Context* ctx) {
  auto make_obj = [ctx](std::string const& name) {
    std::unique_ptr<ObjFunction> obj{ObjFunction::Create(name, ctx)};
    obj->Configure({});
    CheckConfigReload(obj, name);
    EXPECT_STREQ(obj->DefaultEvalMetric(), "rmsle");
    CheckSquaredLogIntercept(obj.get());
    return obj;
  };

  auto legacy = make_obj("reg:squaredlogerror");
  ASSERT_FALSE(legacy->Task().const_hess);
  std::vector<float> preds{0.1f, 0.2f, 0.4f, 0.8f, 1.6f};
  std::vector<float> ones(5, 1.0f);
  std::vector<float> grad{-0.5435f, -0.4257f, -0.25475f, -0.05855f, 0.1009f};
  std::vector<float> hess{1.3205f, 1.0492f, 0.69215f, 0.34115f, 0.1091f};
  CheckObjFunction(legacy, preds, ones, ones, grad, hess);
  CheckObjFunction(legacy, preds, ones, {}, grad, hess);

  auto obj = make_obj("reg:squaredlog1perror");
  ASSERT_TRUE(obj->Task().const_hess);
  auto log2 = std::log(2.0f);
  CheckObjFunction(obj, {-2, 0}, {-0.5f, 1}, {}, {-2 + log2, -log2}, {1, 1});
  CheckObjFunction(obj, {-2, 0}, {-0.5f, 1}, {2, 3}, {2 * (-2 + log2), -3 * log2}, {2, 3});
  ASSERT_THAT([&] { CheckObjFunction(obj, {0}, {-1}, {}, {0}, {0}); },
              GMockThrow("label must be greater than -1"));
  ASSERT_THAT([&] { CheckProbaToMargin(obj, -1, 0); },
              GMockThrow("base_score must be greater than -1"));

  linalg::Vector<float> score{{-0.5f}, {1}, ctx->Device()};
  obj->ProbToMargin(&score);
  ASSERT_NEAR(score(0), -log2, kRtEps);
  obj->PredTransform(score.Data(), {1, 1});
  ASSERT_NEAR(score(0), -0.5f, kRtEps);

  HostDeviceVector<float> extreme{-100.0f, 100.0f};
  obj->PredTransform(&extreme, {2, 1});
  ASSERT_EQ(extreme.ConstHostVector()[0], std::nextafter(-1.0f, 0.0f));
  ASSERT_EQ(extreme.ConstHostVector()[1], std::numeric_limits<float>::max());
}

void TestLogisticRegressionGPair(const Context* ctx) {
  std::string obj_name = "reg:logistic";
  std::vector<std::pair<std::string, std::string>> args;
  std::unique_ptr<ObjFunction> obj{ObjFunction::Create(obj_name, ctx)};

  obj->Configure(args);
  CheckConfigReload(obj, obj_name);
  // clang-format off
  CheckObjFunction(obj,
                   {   0,  0.1f,  0.9f,    1,    0,   0.1f,  0.9f,      1},  // preds
                   {   0,    0,    0,    0,    1,     1,     1,     1},  // labels
                   {   1,    1,    1,    1,    1,     1,     1,     1},  // weights
                   { 0.5f, 0.52f, 0.71f, 0.73f, -0.5f, -0.47f, -0.28f, -0.26f},  // out_grad
                   {0.25f, 0.24f, 0.20f, 0.19f, 0.25f,  0.24f,  0.20f,  0.19f});  // out_hess
  // clang-format on
}

void TestLogisticRegressionBasic(const Context* ctx) {
  std::string obj_name = "reg:logistic";
  std::vector<std::pair<std::string, std::string>> args;
  std::unique_ptr<ObjFunction> obj{ObjFunction::Create(obj_name, ctx)};

  obj->Configure(args);
  CheckConfigReload(obj, obj_name);

  // test label validation
  EXPECT_ANY_THROW(CheckObjFunction(obj, {0}, {10}, {1}, {0}, {0}))
      << "Expected error when label not in range [0,1f] for LogisticRegression";

  // test ProbToMargin
  CheckProbaToMargin(obj, 0.1f, -2.197f);
  CheckProbaToMargin(obj, 0.5f, 0);
  CheckProbaToMargin(obj, 0.9f, 2.197f);
  ASSERT_THAT([&] { CheckProbaToMargin(obj, 10, 0); }, GMockThrow("base_score must be in (0,1)"));

  // test PredTransform
  HostDeviceVector<bst_float> io_preds = {0, 0.1f, 0.5f, 0.9f, 1};
  std::vector<bst_float> out_preds = {0.5f, 0.524f, 0.622f, 0.710f, 0.731f};
  obj->PredTransform(&io_preds, {io_preds.Size(), 1});
  auto& preds = io_preds.HostVector();
  for (int i = 0; i < static_cast<int>(io_preds.Size()); ++i) {
    EXPECT_NEAR(preds[i], out_preds[i], 0.01f);
  }
}

void TestLogisticRegressionInitEstimation(const Context* ctx) {
  MetaInfo info;
  info.num_row_ = 4;
  info.labels.Reshape(4, 1);
  info.labels.Data()->HostVector() = {0.0f, 0.0f, 1.0f, 1.0f};
  info.weights_.HostVector() = {1.0f, 2.0f, 3.0f, 4.0f};

  auto const expected = 14.0f / 17.0f;
  for (std::string name : {"reg:logistic", "binary:logistic", "binary:logitraw"}) {
    std::unique_ptr<ObjFunction> obj{ObjFunction::Create(name, ctx)};
    obj->Configure({{"scale_pos_weight", "2.0"}});
    linalg::Vector<float> base_score;
    obj->InitEstimation(info, &base_score);
    auto const actual = base_score.HostView()(0);
    auto const expected_score = name == "binary:logitraw" ? common::Logit(expected) : expected;
    ASSERT_NEAR(actual, expected_score, kRtEps);
  }
}

void TestsLogisticRawGPair(const Context* ctx) {
  std::string obj_name = "binary:logitraw";
  std::vector<std::pair<std::string, std::string>> args;
  std::unique_ptr<ObjFunction> obj{ObjFunction::Create(obj_name, ctx)};
  obj->Configure(args);
  // clang-format off
  CheckObjFunction(obj,
                   {   0,  0.1f,  0.9f,    1,    0,   0.1f,   0.9f,     1},
                   {   0,    0,    0,    0,    1,     1,     1,     1},
                   {   1,    1,    1,    1,    1,     1,     1,     1},
                   { 0.5f, 0.52f, 0.71f, 0.73f, -0.5f, -0.47f, -0.28f, -0.26f},
                   {0.25f, 0.24f, 0.20f, 0.19f, 0.25f,  0.24f,  0.20f,  0.19f});
  // clang-format on
}

void TestPoissonRegressionGPair(const Context* ctx) {
  std::vector<std::pair<std::string, std::string>> args;
  std::unique_ptr<ObjFunction> obj{ObjFunction::Create("count:poisson", ctx)};

  obj->Configure(args);
  // clang-format off
  CheckObjFunction(obj,
                   {  -2,    -1,     0,    1,   -2,    -1,     0,    1},
                   {   0,     0,     0,    0,    1,     2,     3,    4},
                   {   1,     1,     1,    1,    1,     1,     1,    1},
                   { .14f,  .37f,     1, 2.71f, -.86f, -1.63f,    -2, -1.28f},
                   { .09f, .245f, .667f, 1.812f, .424f,  .912f, 1.667f, 3.146f});
  CheckObjFunction(obj,
                   {  -2,    -1,     0,    1,   -2,    -1,     0,    1},
                   {   0,     0,     0,    0,    1,     2,     3,    4},
                   {},  // Empty weight
                   { .14f,  .37f,     1, 2.71f, -.86f, -1.63f,    -2, -1.28f},
                   { .09f, .245f, .667f, 1.812f, .424f,  .912f, 1.667f, 3.146f});
  // clang-format on
}

void TestPoissonRegressionBasic(const Context* ctx) {
  std::vector<std::pair<std::string, std::string>> args;
  std::unique_ptr<ObjFunction> obj{ObjFunction::Create("count:poisson", ctx)};

  Json legacy_config{Object{}};
  legacy_config["name"] = String{"count:poisson"};
  legacy_config["poisson_regression_param"] = Object{};
  legacy_config["poisson_regression_param"]["max_delta_step"] = String{"7E-1"};
  ASSERT_NO_THROW(obj->LoadConfig(legacy_config));

  obj->Configure(args);
  auto config = CheckConfigReload(obj, "count:poisson");
  auto const& config_obj = get<Object const>(config);
  ASSERT_EQ(config_obj.size(), 1);

  // test label validation
  EXPECT_ANY_THROW(CheckObjFunction(obj, {0}, {-1}, {1}, {0}, {0}))
      << "Expected error when label < 0 for PoissonRegression";

  // test ProbToMargin
  CheckProbaToMargin(obj, 0.1f, -2.30f);
  CheckProbaToMargin(obj, 0.5f, -0.69f);
  CheckProbaToMargin(obj, 0.9f, -0.10f);
  // A zero or negative intercept is bounded away from zero.
  CheckProbaToMargin(obj, 0.0f, std::log(kRtEps));
  CheckProbaToMargin(obj, -1.0f, std::log(kRtEps));

  // test PredTransform
  HostDeviceVector<bst_float> io_preds = {0, 0.1f, 0.5f, 0.9f, 1};
  std::vector<bst_float> out_preds = {1, 1.10f, 1.64f, 2.45f, 2.71f};
  obj->PredTransform(&io_preds, {io_preds.Size(), 1});
  auto& preds = io_preds.HostVector();
  for (int i = 0; i < static_cast<int>(io_preds.Size()); ++i) {
    EXPECT_NEAR(preds[i], out_preds[i], 0.01f);
  }
}

void TestGammaRegressionGPair(const Context* ctx) {
  std::vector<std::pair<std::string, std::string>> args;
  std::unique_ptr<ObjFunction> obj{ObjFunction::Create("reg:gamma", ctx)};

  obj->Configure(args);
  // clang-format off
  CheckObjFunction(obj,
                   {0, 0.1f, 0.9f, 1, 0,  0.1f,  0.9f,    1},
                   {2,   2,   2,   2, 1,    1,    1,    1},
                   {1,   1,   1,   1, 1,    1,    1,    1},
                   {-1,  -0.809, 0.187, 0.264, 0, 0.09f, 0.59f, 0.63f},
                   {1.667f, 1.540f, .875f, .824f, 1, .937f, .604f, .579f});
  CheckObjFunction(obj,
                   {0, 0.1f, 0.9f, 1, 0,  0.1f,  0.9f,    1},
                   {2,   2,   2,   2, 1,    1,    1,    1},
                   {},  // Empty weight
                   {-1,  -0.809, 0.187, 0.264, 0, 0.09f, 0.59f, 0.63f},
                   {1.667f, 1.540f, .875f, .824f, 1, .937f, .604f, .579f});
  // clang-format on
}

void TestGammaRegressionBasic(const Context* ctx) {
  std::vector<std::pair<std::string, std::string>> args;
  std::unique_ptr<ObjFunction> obj{ObjFunction::Create("reg:gamma", ctx)};

  auto used = obj->Configure({{"scale_pos_weight", "2.0"}});
  EXPECT_EQ(used.count("scale_pos_weight"), 0);

  Json legacy_config{Object{}};
  legacy_config["name"] = String{"reg:gamma"};
  legacy_config["reg_loss_param"] = Object{};
  legacy_config["reg_loss_param"]["scale_pos_weight"] = String{"2"};
  ASSERT_NO_THROW(obj->LoadConfig(legacy_config));
  auto config = CheckConfigReload(obj, "reg:gamma");
  ASSERT_EQ(get<Object const>(config).size(), 1);

  // test label validation
  EXPECT_ANY_THROW(CheckObjFunction(obj, {0}, {0}, {1}, {0}, {0}))
      << "Expected error when label = 0 for GammaRegression";
  EXPECT_ANY_THROW(CheckObjFunction(obj, {-1}, {-1}, {1}, {-1}, {-3}))
      << "Expected error when label < 0 for GammaRegression";

  // test ProbToMargin
  CheckProbaToMargin(obj, 0.1f, -2.30f);
  CheckProbaToMargin(obj, 0.5f, -0.69f);
  CheckProbaToMargin(obj, 0.9f, -0.10f);

  // test PredTransform
  HostDeviceVector<bst_float> io_preds = {0, 0.1f, 0.5f, 0.9f, 1};
  std::vector<bst_float> out_preds = {1, 1.10f, 1.64f, 2.45f, 2.71f};
  obj->PredTransform(&io_preds, {io_preds.Size(), 1});
  auto& preds = io_preds.HostVector();
  for (int i = 0; i < static_cast<int>(io_preds.Size()); ++i) {
    EXPECT_NEAR(preds[i], out_preds[i], 0.01f);
  }
}

void TestTweedieRegressionGPair(const Context* ctx) {
  std::vector<std::pair<std::string, std::string>> args;
  std::unique_ptr<ObjFunction> obj{ObjFunction::Create("reg:tweedie", ctx)};

  args.emplace_back("tweedie_variance_power", "1.1f");
  obj->Configure(args);
  // clang-format off
  CheckObjFunction(obj,
                   {   0,  0.1f,  0.9f,    1, 0,  0.1f,  0.9f,    1},
                   {   0,    0,    0,    0, 1,    1,    1,    1},
                   {   1,    1,    1,    1, 1,    1,    1,    1},
                   {   1, 1.09f, 2.24f, 2.45f, 0, 0.10f, 1.33f, 1.55f},
                   {.633f, .693f, 1.424f, 1.558f, 1, 1.056f, 1.759f, 1.890f});
  CheckObjFunction(obj,
                   {   0,  0.1f,  0.9f,    1, 0,  0.1f,  0.9f,    1},
                   {   0,    0,    0,    0, 1,    1,    1,    1},
                   {},  // Empty weight.
                   {   1, 1.09f, 2.24f, 2.45f, 0, 0.10f, 1.33f, 1.55f},
                   {.633f, .693f, 1.424f, 1.558f, 1, 1.056f, 1.759f, 1.890f});
  // clang-format on
  ASSERT_EQ(obj->DefaultEvalMetric(), std::string{"tweedie-nloglik@1.1"});

  std::unique_ptr<ObjFunction> poisson_endpoint{ObjFunction::Create("reg:tweedie", ctx)};
  poisson_endpoint->Configure({{"tweedie_variance_power", "1"}});
  // clang-format off
  CheckObjFunction(poisson_endpoint,
                   {  -2,    -1,     0,    1,   -2,    -1,     0,    1},
                   {   0,     0,     0,    0,    1,     2,     3,    4},
                   {   1,     1,     1,    1,    1,     1,     1,    1},
                   { .14f,  .37f,     1, 2.71f, -.86f, -1.63f,    -2, -1.28f},
                   { .09f, .245f, .667f, 1.812f, .424f,  .912f, 1.667f, 3.146f});
  // clang-format on
}

void TestTweedieRegressionBasic(const Context* ctx) {
  std::vector<std::pair<std::string, std::string>> args;
  std::unique_ptr<ObjFunction> obj{ObjFunction::Create("reg:tweedie", ctx)};

  obj->Configure(args);
  CheckConfigReload(obj, "reg:tweedie");

  // test label validation
  EXPECT_ANY_THROW(CheckObjFunction(obj, {0}, {-1}, {1}, {0}, {0}))
      << "Expected error when label < 0 for TweedieRegression";

  // test ProbToMargin
  CheckProbaToMargin(obj, 0.1f, -2.30f);
  CheckProbaToMargin(obj, 0.5f, -0.69f);
  CheckProbaToMargin(obj, 0.9f, -0.10f);
  // A zero intercept, estimated from all-zero labels, is bounded away from zero.
  CheckProbaToMargin(obj, 0.0f, std::log(kRtEps));
  CheckProbaToMargin(obj, -1.0f, std::log(kRtEps));

  // test PredTransform
  HostDeviceVector<bst_float> io_preds = {0, 0.1f, 0.5f, 0.9f, 1};
  std::vector<bst_float> out_preds = {1, 1.10f, 1.64f, 2.45f, 2.71f};
  obj->PredTransform(&io_preds, {io_preds.Size(), 1});
  auto& preds = io_preds.HostVector();
  for (int i = 0; i < static_cast<int>(io_preds.Size()); ++i) {
    EXPECT_NEAR(preds[i], out_preds[i], 0.01f);
  }
}

void TestNormalRegression(const Context* ctx) {
  std::unique_ptr<ObjFunction> obj{ObjFunction::Create("reg:normal", ctx)};
  obj->Configure({});
  CheckConfigReload(obj, "reg:normal");
  ASSERT_EQ(obj->DefaultEvalMetric(), std::string{"normal-nloglik"});

  MetaInfo info;
  info.num_row_ = 2;
  info.labels.Reshape(2, 1);
  info.labels.Data()->HostVector() = {1.0f, 3.0f};
  info.weights_.HostVector() = {1.0f, 3.0f};
  ASSERT_EQ(obj->Targets(info), 2);

  HostDeviceVector<float> preds{{0.0f, 0.0f, 2.0f, std::log(4.0f)}};
  linalg::Matrix<GradientPair> gpair;
  obj->GetGradient(preds, info, 0, &gpair);
  auto result = gpair.HostView();
  ASSERT_EQ(result.Shape(0), 2);
  ASSERT_EQ(result.Shape(1), 2);
  EXPECT_NEAR(result(0, 0).GetGrad(), -1.0f, kRtEps);
  EXPECT_NEAR(result(0, 0).GetHess(), 1.0f, kRtEps);
  EXPECT_NEAR(result(0, 1).GetGrad(), 0.0f, kRtEps);
  EXPECT_NEAR(result(0, 1).GetHess(), 0.5f, kRtEps);
  EXPECT_NEAR(result(1, 0).GetGrad(), -0.75f, kRtEps);
  EXPECT_NEAR(result(1, 0).GetHess(), 0.75f, kRtEps);
  EXPECT_NEAR(result(1, 1).GetGrad(), 1.125f, kRtEps);
  EXPECT_NEAR(result(1, 1).GetHess(), 0.75f, kRtEps);

  linalg::Vector<float> base_score;
  obj->InitEstimation(info, &base_score);
  auto intercept = base_score.HostView();
  ASSERT_EQ(intercept.Size(), 2);
  EXPECT_NEAR(intercept(0), 2.5f, kRtEps);
  EXPECT_NEAR(intercept(1), std::log(0.75f), kRtEps);

  // Variance can exceed float range while log variance is still representable.
  constexpr float kLargeLabel = 1.0e20f;
  info.labels.Data()->HostVector() = {-kLargeLabel, kLargeLabel};
  for (auto weighted : {false, true}) {
    info.weights_.HostVector() = weighted ? std::vector<float>{1.0f, 3.0f} : std::vector<float>{};
    obj->InitEstimation(info, &base_score);
    auto large_intercept = base_score.HostView();
    auto expected_mean = weighted ? 0.5 * kLargeLabel : 0.0;
    auto expected_variance =
        (weighted ? 0.75 : 1.0) * static_cast<double>(kLargeLabel) * kLargeLabel;
    EXPECT_NEAR(large_intercept(0), expected_mean, kLargeLabel * 1.0e-6);
    EXPECT_FLOAT_EQ(large_intercept(1), static_cast<float>(std::log(expected_variance)));
  }
  info.weights_.HostVector() = {1.0f, 3.0f};

  HostDeviceVector<float> wrong_size{{0.0f, 0.0f}};
  EXPECT_ANY_THROW(obj->GetGradient(wrong_size, info, 0, &gpair));

  // Extreme finite margins can overflow both exp(-log_variance) and residual squared in
  // float arithmetic. Zero-weight rows must remain zero even in these regimes.
  info.num_row_ = 1;
  info.labels.Reshape(1, 1);
  info.labels.Data()->HostVector() = {0.0f};
  for (auto mean : {0.0f, 1.0e-20f, std::numeric_limits<float>::max()}) {
    for (auto log_variance : {-1000.0f, -100.0f, 1000.0f}) {
      for (auto weight : {0.0f, 1.0f}) {
        info.weights_.HostVector() = {weight};
        preds.HostVector() = {mean, log_variance};
        obj->GetGradient(preds, info, 0, &gpair);
        auto pairs = gpair.HostView();
        for (std::size_t j = 0; j < 2; ++j) {
          EXPECT_TRUE(std::isfinite(pairs(0, j).GetGrad()));
          EXPECT_TRUE(std::isfinite(pairs(0, j).GetHess()));
          if (weight == 0.0f) {
            EXPECT_EQ(pairs(0, j).GetGrad(), 0.0f);
            EXPECT_EQ(pairs(0, j).GetHess(), 0.0f);
          }
        }
      }
    }
  }

  info.labels.Reshape(1, 2);
  EXPECT_ANY_THROW(static_cast<void>(obj->Targets(info)));
}

void TestCoxRegressionGPair(const Context* ctx) {
  std::vector<std::pair<std::string, std::string>> args;
  std::unique_ptr<ObjFunction> obj{ObjFunction::Create("survival:cox", ctx)};

  obj->Configure(args);
  // clang-format off
  CheckObjFunction(obj,
                   { 0, 0.1f, 0.9f,       1,       0,    0.1f,   0.9f,       1},
                   { 0,   -2,   -2,       2,       3,       5,    -10,     100},
                   { 1,    1,    1,       1,       1,       1,      1,       1},
                   { 0, 0.081f, 0.181f, -0.799f, -0.788f, -0.590f, 0.910f,  1.006f},
                   { 0, 0.074f, 0.148f,  0.160f,  0.186f,  0.348f, 0.610f,  0.639f});
  // Tied event times, with events placed before and after the censored sample of the same time.
  CheckObjFunction(obj,
                   {      0,   0.1f,    0.9f,       1,       0,    0.1f,   0.9f,      1},
                   {      0,     -2,       2,       2,       3,       5,     -5,      5},
                   {      1,      1,       1,       1,       1,       1,      1,      1},
                   {      0, 0.163f, -0.637f, -0.599f, -0.715f, -0.334f, 1.483f, 0.639f},
                   {      0, 0.150f,  0.297f,  0.320f,  0.255f,  0.568f, 0.997f, 1.045f});
  // clang-format on

  CheckProbaToMargin(obj, 0.5f, -0.69f);
  // A zero or negative intercept is bounded away from zero.
  CheckProbaToMargin(obj, 0.0f, std::log(kRtEps));
  CheckProbaToMargin(obj, -1.0f, std::log(kRtEps));
}

void TestCoxRegressionInitEstimation(const Context* ctx) {
  std::unique_ptr<ObjFunction> obj{ObjFunction::Create("survival:cox", ctx)};
  obj->Configure({});

  MetaInfo info;
  info.num_row_ = 4;
  info.labels = linalg::Tensor<float, 2>{{1.0f, -2.0f, 3.0f, -4.0f}, {4, 1}, ctx->Device()};

  linalg::Vector<float> base_score;
  obj->InitEstimation(info, &base_score);
  ASSERT_EQ(base_score.Size(), 1);
  ASSERT_FLOAT_EQ(base_score(0), 1.0f);
}

void TestAbsoluteError(const Context* ctx) {
  std::unique_ptr<ObjFunction> obj{ObjFunction::Create("reg:absoluteerror", ctx)};
  obj->Configure({});
  CheckConfigReload(obj, "reg:absoluteerror");
  ASSERT_FALSE(obj->Task().const_hess);

  auto check = [&](std::vector<float> const& predts, std::vector<float> const& labels,
                   std::vector<float> const& weights) {
    double sum_weight{0.0};
    double sum_root_residual{0.0};
    for (std::size_t i{0}; i < labels.size(); ++i) {
      auto const w = weights.empty() ? 1.0f : weights[i];
      sum_weight += w;
      sum_root_residual += w * std::sqrt(std::abs(predts[i] - labels[i]));
    }
    auto const root_mean = sum_weight == 0.0 ? 0.0 : sum_root_residual / sum_weight;
    auto const delta = static_cast<float>(root_mean * root_mean);
    std::vector<float> grad(labels.size());
    std::vector<float> hess(labels.size());
    for (std::size_t i{0}; i < labels.size(); ++i) {
      auto const residual = predts[i] - labels[i];
      auto const norm = std::hypot(delta, residual);
      auto const curvature = norm > 0.0f ? delta / norm : 1.0f;
      auto const w = weights.empty() ? 1.0f : weights[i];
      grad[i] = w * residual * curvature;
      hess[i] = w * curvature;
    }
    CheckObjFunction(obj, predts, labels, weights, grad, hess);
  };

  check({0.0f, 2.0f, 5.0f}, {1.0f, 0.0f, 1.0f}, {1.0f, 2.0f, 0.5f});
  check({0.0f, 2.0f, 5.0f}, {1.0f, 0.0f, 1.0f}, {});
  check({1.0f, 2.0f}, {1.0f, 2.0f}, {});

  MetaInfo info;
  info.num_row_ = 2;
  info.labels.Reshape(2, 2);
  info.labels.Data()->HostVector() = {0.0f, 0.0f, 0.0f, 0.0f};
  HostDeviceVector<float> predts{{1.0f, 100.0f, 4.0f, 400.0f}};
  linalg::Matrix<GradientPair> gpair;
  obj->GetGradient(predts, info, 0, &gpair);
  auto h_gpair = gpair.HostView();
  for (std::size_t row{0}; row < 2; ++row) {
    auto const residual = row == 0 ? 1.0f : 4.0f;
    auto const delta = 2.25f;
    auto const curvature = delta / std::hypot(delta, residual);
    ASSERT_NEAR(h_gpair(row, 0).GetGrad(), residual * curvature, kRtEps);
    ASSERT_NEAR(h_gpair(row, 1).GetGrad(), 100.0f * residual * curvature, 1.0e-4f);
    ASSERT_NEAR(h_gpair(row, 0).GetHess(), curvature, kRtEps);
    ASSERT_NEAR(h_gpair(row, 1).GetHess(), curvature, kRtEps);
  }

  auto init = [&](std::vector<float> labels, std::vector<float> const& weights) {
    MetaInfo init_info;
    init_info.num_row_ = labels.size();
    init_info.labels.Reshape(labels.size(), 1);
    init_info.labels.Data()->HostVector() = std::move(labels);
    init_info.weights_.HostVector() = weights;
    linalg::Vector<float> base_score;
    obj->InitEstimation(init_info, &base_score);
    return base_score.HostView()(0);
  };

  for (auto const& weights : std::vector<std::vector<float>>{{}, {1.0f, 2.0f, 3.0f, 4.0f}}) {
    std::vector<float> labels{0.0f, 0.0f, 0.0f, 1000.0f};
    ASSERT_EQ(init(labels, weights), 0.0f);
    std::transform(labels.cbegin(), labels.cend(), labels.begin(),
                   [](float label) { return label + 1000.0f; });
    ASSERT_EQ(init(labels, weights), 1000.0f);
  }
  ASSERT_EQ(obj->DefaultEvalMetric(), std::string{"mae"});
}

void TestExpectileRegressionGPair(const Context* ctx) {
  Args args{{"expectile_alpha", "0.8"}};

  std::unique_ptr<ObjFunction> obj{ObjFunction::Create("reg:expectileerror", ctx)};
  obj->Configure(args);
  CheckConfigReload(obj, "reg:expectileerror");

  std::vector<float> predts{1.0f, 2.0f, 3.0f};
  std::vector<float> labels{3.0f, 2.0f, 1.0f};
  std::vector<float> weights{1.0f, 1.0f, 1.0f};
  std::vector<float> grad{-1.6f, 0.0f, 0.4f};
  std::vector<float> hess{0.8f, 0.2f, 0.2f};
  CheckObjFunction(obj, predts, labels, weights, grad, hess);
  CheckObjFunction(obj, predts, labels, {}, grad, hess);

  ASSERT_EQ(obj->DefaultEvalMetric(), std::string{"expectile"});
}

void TestExpectileRegressionMultiAlpha(const Context* ctx) {
  Args args{{"expectile_alpha", "[0.2, 0.8]"}};

  std::unique_ptr<ObjFunction> obj{ObjFunction::Create("reg:expectileerror", ctx)};
  obj->Configure(args);
  CheckConfigReload(obj, "reg:expectileerror");

  std::vector<float> predts{0.0f, 0.0f, 0.0f, 0.0f};
  std::vector<float> labels{1.0f, 2.0f};
  auto gap = kRtEps + common::SoftPlus(0.0f);
  std::vector<float> grad{-0.2f + 0.8f * (gap - 1.0f), 0.5f * 0.8f * (gap - 1.0f),
                          -0.4f + 0.8f * (gap - 2.0f), 0.5f * 0.8f * (gap - 2.0f)};
  std::vector<float> hess{1.0f, 0.2f, 1.0f, 0.2f};
  CheckObjFunction(obj, predts, labels, {}, grad, hess);
}

void TestExpectileRegressionInitEstimation(const Context* ctx) {
  Args args{{"expectile_alpha", "[0.2, 0.8]"}};
  std::unique_ptr<ObjFunction> obj{ObjFunction::Create("reg:expectileerror", ctx)};
  obj->Configure(args);

  MetaInfo info;
  info.num_row_ = 10;
  info.labels.ModifyInplace([&](HostDeviceVector<float>* data, common::Span<std::size_t> shape) {
    data->SetDevice(ctx->Device());
    data->Resize(info.num_row_);
    shape[0] = info.num_row_;
    shape[1] = 1;

    auto& h_labels = data->HostVector();
    for (std::size_t i = 0; i < info.num_row_; ++i) {
      h_labels[i] = static_cast<float>(i);
    }
  });

  linalg::Vector<float> base_scores;
  obj->InitEstimation(info, &base_scores);
  ASSERT_EQ(base_scores.Size(), 2);
  auto one_step = [&](float alpha) {
    double sum_w = 0.0;
    double sum_wy = 0.0;
    double mean = 4.5;
    for (std::size_t i = 0; i < info.num_row_; ++i) {
      double label = static_cast<double>(i);
      double diff = mean - label;
      double w = diff >= 0.0 ? (1.0 - alpha) : alpha;
      sum_w += w;
      sum_wy += w * label;
    }
    return static_cast<float>(sum_wy / sum_w);
  };
  ASSERT_NEAR(base_scores(0), one_step(0.2f), kRtEps);
  ASSERT_NEAR(base_scores(1), one_step(0.8f), kRtEps);
}

void TestPseudoHuber(const Context* ctx) {
  Args args;

  std::unique_ptr<ObjFunction> obj{ObjFunction::Create("reg:pseudohubererror", ctx)};
  obj->Configure(args);
  CheckConfigReload(obj, "reg:pseudohubererror");

  CheckObjFunction(obj, {0.1f, 0.2f, 0.4f, 0.8f, 1.6f},                          // pred
                   {1.0f, 1.0f, 1.0f, 1.0f, 1.0f},                               // labels
                   {1.0f, 1.0f, 1.0f, 1.0f, 1.0f},                               // weights
                   {-0.668965f, -0.624695f, -0.514496f, -0.196116f, 0.514496f},  // out_grad
                   {0.743294f, 0.780869f, 0.857493f, 0.980581f, 0.857493f});     // out_hess
  CheckObjFunction(obj, {0.1f, 0.2f, 0.4f, 0.8f, 1.6f},                          // pred
                   {1.0f, 1.0f, 1.0f, 1.0f, 1.0f},                               // labels
                   {},                                                           // empty weights
                   {-0.668965f, -0.624695f, -0.514496f, -0.196116f, 0.514496f},  // out_grad
                   {0.743294f, 0.780869f, 0.857493f, 0.980581f, 0.857493f});     // out_hess
  ASSERT_EQ(obj->DefaultEvalMetric(), std::string{"mphe"});

  obj->Configure({{"huber_slope", "0.1"}});
  CheckConfigReload(obj, "reg:pseudohubererror");
  CheckObjFunction(obj, {0.1f, 0.2f, 0.4f, 0.8f, 1.6f},                          // pred
                   {1.0f, 1.0f, 1.0f, 1.0f, 1.0f},                               // labels
                   {1.0f, 1.0f, 1.0f, 1.0f, 1.0f},                               // weights
                   {-0.099388f, -0.099228f, -0.098639f, -0.089443f, 0.098639f},  // out_grad
                   {0.110432f, 0.124035f, 0.164399f, 0.447214f, 0.164399f});     // out_hess

  // Curvature must not vanish cubically in the tails: -g/h should move to the label.
  CheckObjFunction(obj, {0.0f, 0.0f, 0.0f}, {-1000.0f, 0.0f, 1000.0f}, {2.0f, 1.0f, 0.0f},
                   {0.2f, 0.0f, 0.0f}, {0.0002f, 1.0f, 0.0f});

  // The quadratic touches the loss and upper-bounds it, including steps crossing the label.
  for (float slope : {0.1f, 1.0f, 10.0f}) {
    obj::PseudoHuberGradient gradient{slope};
    auto loss = [=](double residual) {
      return slope * slope * (std::hypot(1.0, residual / slope) - 1.0);
    };
    for (float residual : {-100.0f, -1.0f, 0.0f, 1.0f, 100.0f}) {
      auto pair = gradient(residual, 0.0f, 1.0f);
      EXPECT_NEAR(-pair.GetGrad() / pair.GetHess(), -residual, 1e-4);
      for (double step : {-200.0, -2.0, 0.0, 2.0, 200.0}) {
        auto bound = loss(residual) + pair.GetGrad() * step + 0.5 * pair.GetHess() * step * step;
        EXPECT_LE(loss(residual + step), bound + 1e-5 * (1.0 + std::abs(bound)));
      }
    }
  }

  // The same curvature is used by the one-step intercept initializer. A constant response
  // far from zero must initialize at that response, not at a cubically amplified Newton step.
  MetaInfo info;
  info.num_row_ = 2;
  info.labels.Reshape(2, 1);
  info.labels.Data()->HostVector() = {1000.0f, 1000.0f};
  linalg::Vector<float> intercept;
  obj->InitEstimation(info, &intercept);
  ASSERT_NEAR(intercept(0), 1000.0f, 1e-2);
}

}  // namespace xgboost
