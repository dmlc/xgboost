/**
 * Copyright 2018-2025, XGBoost contributors
 */
#include "test_multiclass_obj.h"

#include <xgboost/context.h>
#include <xgboost/objective.h>

#include <cmath>    // for exp, fabs
#include <cstddef>  // for size_t
#include <limits>   // for numeric_limits
#include <string>   // for to_string
#include <vector>   // for vector

#include "../helpers.h"

namespace xgboost {

void TestSoftmaxMultiClassObjGPair(const Context* ctx) {
  std::vector<std::pair<std::string, std::string>> args{{"num_class", "3"}};
  std::unique_ptr<ObjFunction> obj{ObjFunction::Create("multi:softmax", ctx)};

  obj->Configure(args);
  CheckConfigReload(obj, "multi:softmax");

  // Non-unit, distinct weights so that the test detects the weight scaling of both the
  // gradient and the pseudo-Hessian.
  CheckObjFunction(obj, {1.0f, 0.0f, 2.0f, 2.0f, 0.0f, 1.0f},     // preds
                   {1.0f, 0.0f},                                  // labels
                   {0.5f, 2.0f},                                  // weights
                   {0.12f, -0.45f, 0.33f, -0.67f, 0.18f, 0.49f},  // grad = w (p - y)
                   {0.12f, 0.45f, 0.33f, 0.67f, 0.18f, 0.49f});   // hess = w |p - y|

  CheckObjFunction(obj, {1.0f, 0.0f, 2.0f, 2.0f, 0.0f, 1.0f},     // preds
                   {1.0f, 0.0f},                                  // labels
                   {},                                            // weights
                   {0.24f, -0.91f, 0.66f, -0.33f, 0.09f, 0.24f},  // grad
                   {0.24f, 0.91f, 0.67f, 0.33f, 0.09f, 0.24f});   // hess = |grad|

  // Softmax is invariant to adding a constant to every class of a row, so the gradient must
  // not change when all predictions of a row are large and negative.
  CheckObjFunction(obj, {-109.0f, -110.0f, -108.0f, -108.0f, -110.0f, -109.0f},  // preds - 110
                   {1.0f, 0.0f},                                                 // labels
                   {},                                                           // weights
                   {0.24f, -0.91f, 0.66f, -0.33f, 0.09f, 0.24f},                 // grad
                   {0.24f, 0.91f, 0.67f, 0.33f, 0.09f, 0.24f});                  // hess = |grad|

  // Zero weights and saturated logits must clamp the pseudo-Hessian to the 1e-16f floor.
  {
    HostDeviceVector<float> preds{1000.0f, -1000.0f, -1000.0f, 1.0f, 0.0f, 2.0f};
    MetaInfo info;
    info.num_row_ = 2;
    info.labels.Reshape(2, 1);
    info.labels.HostView()(0, 0) = 0.0f;
    info.labels.HostView()(1, 0) = 2.0f;
    info.weights_.HostVector() = {1.0f, 0.0f};
    linalg::Matrix<GradientPair> gpair;
    obj->GetGradient(preds, info, 0, &gpair);
    auto hv = gpair.HostView();
    for (std::size_t r = 0; r < 2; ++r) {
      for (std::size_t k = 0; k < 3; ++k) {
        EXPECT_EQ(hv(r, k).GetGrad(), 0.0f);
        EXPECT_EQ(hv(r, k).GetHess(), 1e-16f);
      }
    }
  }

  // Exercise class counts larger than the per-thread stack scratch buffer (256) with boundary
  // labels, distinct weights, and high-precision reference comparison.
  {
    constexpr std::size_t kNumClasses = 260;
    constexpr std::size_t kNumRows = 5;
    std::unique_ptr<ObjFunction> large_obj{ObjFunction::Create("multi:softprob", ctx)};
    large_obj->Configure({{"num_class", std::to_string(kNumClasses)}});

    HostDeviceVector<float> preds(kNumRows * kNumClasses);
    auto& pv = preds.HostVector();
    for (std::size_t r = 0; r < kNumRows; ++r) {
      for (std::size_t k = 0; k < kNumClasses; ++k) {
        pv[r * kNumClasses + k] =
            -50.0f * static_cast<float>(r) + static_cast<float>((k * 17 + r * 13) % 29) * 0.25f;
      }
    }
    MetaInfo info;
    info.num_row_ = kNumRows;
    info.labels.Reshape(kNumRows, 1);
    auto lv = info.labels.HostView();
    lv(0, 0) = 0.0f;
    lv(1, 0) = 255.0f;
    lv(2, 0) = 256.0f;
    lv(3, 0) = 259.0f;
    lv(4, 0) = 259.0f;
    info.weights_.HostVector() = {1.0f, 0.5f, 2.0f, 0.0f, 1.5f};

    linalg::Matrix<GradientPair> gpair;
    large_obj->GetGradient(preds, info, 0, &gpair);
    auto hv = gpair.HostView();
    auto const& wv = info.weights_.ConstHostVector();

    for (std::size_t r = 0; r < kNumRows; ++r) {
      double wmax = static_cast<double>(std::numeric_limits<float>::lowest());
      for (std::size_t k = 0; k < kNumClasses; ++k) {
        double v = static_cast<double>(pv[r * kNumClasses + k]);
        if (v > wmax) {
          wmax = v;
        }
      }
      double wsum = 0.0;
      for (std::size_t k = 0; k < kNumClasses; ++k) {
        wsum += std::exp(static_cast<double>(pv[r * kNumClasses + k]) - wmax);
      }
      double grad_sum = 0.0;
      for (std::size_t k = 0; k < kNumClasses; ++k) {
        double p = std::exp(static_cast<double>(pv[r * kNumClasses + k]) - wmax) / wsum;
        double raw = (static_cast<double>(lv(r, 0)) == static_cast<double>(k)) ? p - 1.0 : p;
        double w = static_cast<double>(wv[r]);
        float expected_g = static_cast<float>(raw * w);
        float expected_h = static_cast<float>(std::max(std::fabs(raw) * w, 1e-16));
        EXPECT_NEAR(hv(r, k).GetGrad(), expected_g, 1e-6f);
        EXPECT_NEAR(hv(r, k).GetHess(), expected_h, 1e-6f);
        if (wv[r] == 0.0f) {
          EXPECT_EQ(hv(r, k).GetHess(), 1e-16f);
        }
        grad_sum += static_cast<double>(hv(r, k).GetGrad());
      }
      EXPECT_NEAR(grad_sum, 0.0, 1e-5);
    }
  }

  ASSERT_NO_THROW({ [[maybe_unused]] auto _ = obj->DefaultEvalMetric(); });
}

void TestSoftmaxMultiClassBasic(const Context* ctx) {
  std::vector<std::pair<std::string, std::string>> args{
      std::pair<std::string, std::string>("num_class", "3")};

  std::unique_ptr<ObjFunction> obj{ObjFunction::Create("multi:softmax", ctx)};
  obj->Configure(args);
  CheckConfigReload(obj, "multi:softmax");

  HostDeviceVector<bst_float> io_preds = {2.0f, 0.0f, 1.0f, 1.0f, 0.0f, 2.0f};
  std::vector<bst_float> out_preds = {0.0f, 2.0f};
  std::vector<bst_ulong> shape{2, 3};
  shape = obj->PredTransform(&io_preds, shape);
  ASSERT_EQ(shape, (std::vector<bst_ulong>{2, 1}));

  auto& preds = io_preds.HostVector();

  for (int i = 0; i < static_cast<int>(io_preds.Size()); ++i) {
    EXPECT_NEAR(preds[i], out_preds[i], 0.01f);
  }
  io_preds.Resize(0);
  shape = {0, 3};
  shape = obj->PredTransform(&io_preds, shape);
  ASSERT_EQ(shape, (std::vector<bst_ulong>{0, 1}));
  ASSERT_EQ(io_preds.Size(), 0);
}

void TestSoftprobMultiClassBasic(const Context* ctx) {
  std::vector<std::pair<std::string, std::string>> args{
      std::pair<std::string, std::string>("num_class", "3")};

  std::unique_ptr<ObjFunction> obj{ObjFunction::Create("multi:softprob", ctx)};
  obj->Configure(args);
  CheckConfigReload(obj, "multi:softprob");

  HostDeviceVector<bst_float> io_preds = {2.0f, 0.0f, 1.0f};
  std::vector<bst_float> out_preds = {0.66524096f, 0.09003057f, 0.24472847f};

  std::vector<bst_ulong> shape{1, 3};
  shape = obj->PredTransform(&io_preds, shape);
  ASSERT_EQ(shape, (std::vector<bst_ulong>{1, 3}));
  auto& preds = io_preds.HostVector();

  for (int i = 0; i < static_cast<int>(io_preds.Size()); ++i) {
    EXPECT_NEAR(preds[i], out_preds[i], 0.01f);
  }
  io_preds.Resize(0);
  shape = {0, 3};
  shape = obj->PredTransform(&io_preds, shape);
  ASSERT_EQ(shape, (std::vector<bst_ulong>{0, 3}));
  ASSERT_EQ(io_preds.Size(), 0);
}

}  // namespace xgboost
