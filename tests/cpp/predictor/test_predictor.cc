/**
 * Copyright 2020-2026, XGBoost Contributors
 */
#include "test_predictor.h"

#include <gtest/gtest.h>
#include <xgboost/context.h>             // for Context
#include <xgboost/data.h>                // for DMatrix, BatchIterator, BatchSet, MetaInfo
#include <xgboost/host_device_vector.h>  // for HostDeviceVector
#include <xgboost/json.h>                // for Json
#include <xgboost/string_view.h>         // for StringView

#include <limits>         // for numeric_limits
#include <memory>         // for shared_ptr
#include <unordered_map>  // for unordered_map
#include <utility>        // for move
#include <vector>         // for vector

#include "../../../src/common/bitfield.h"              // for LBitField32
#include "../../../src/common/kernel.h"                // for DispatchKernel
#include "../../../src/data/iterative_dmatrix.h"       // for IterativeDMatrix
#include "../../../src/data/proxy_dmatrix.h"           // for DMatrixProxy
#include "../../../src/gbm/gbtree.h"                   // for PredictionContainer
#include "../../../src/predictor/prediction_kernel.h"  // for PredictLeafKernel
#include "../../../src/tree/sample_position.h"         // for SamplePosition
#include "../../../src/tree/tree_view.h"               // for MultiTargetTreeView
#include "../collective/test_worker.h"                 // for TestDistributedGlobal
#include "../helpers.h"          // for GetDMatrixFromData, RandomDataGenerator
#include "xgboost/json.h"        // for Json, Object, get, String
#include "xgboost/linalg.h"      // for MakeVec, Tensor, TensorView, Vector
#include "xgboost/logging.h"     // for CHECK
#include "xgboost/span.h"        // for operator!=, SpanIterator, Span
#include "xgboost/tree_model.h"  // for RegTree

namespace xgboost {
void TestInitOutPredictions(Context const *ctx) {
  for (bool vector_score : {false, true}) {
    auto score = vector_score ? linalg::Vector<float>{{0.25f, 0.5f, 0.75f}, {3}, ctx->Device()}
                              : linalg::Vector<float>{{0.5f}, {1}, ctx->Device()};
    LearnerModelState mparam{2, std::move(score), 1, 3, MultiStrategy::kMultiOutputTree};
    gbm::GBTreeModel model{&mparam, ctx};
    MetaInfo info;
    info.num_row_ = 2;
    HostDeviceVector<float> predictions;
    auto expected = vector_score ? std::vector<float>{0.25f, 0.5f, 0.75f, 0.25f, 0.5f, 0.75f}
                                 : std::vector<float>(6, 0.5f);
    for (int repeat = 0; repeat < 2; ++repeat) {
      predictor::InitOutPredictions(ctx, info, &predictions, model);
      EXPECT_EQ(predictions.ConstHostVector(), std::vector<float>(6, 0.0f));
      predictor::AddIntercept(ctx, info, predictions, &predictions, model);
      EXPECT_EQ(predictions.ConstHostVector(), expected);
      EXPECT_EQ(predictions.Device(), ctx->Device());
      predictions.Fill(-1.0f);
    }

    info.base_margin_ = linalg::Matrix<float>{{1, 2, 3, 4, 5, 6}, {2, 3}, ctx->Device()};
    predictor::InitOutPredictions(ctx, info, &predictions, model);
    predictor::AddIntercept(ctx, info, predictions, &predictions, model);
    EXPECT_EQ(predictions.ConstHostVector(), (std::vector<float>{1, 2, 3, 4, 5, 6}));

    // Equal element counts must not hide an incorrect margin shape.
    info.base_margin_.Reshape(3, 2);
    EXPECT_THROW(predictor::InitOutPredictions(ctx, info, &predictions, model), dmlc::Error);

    info.base_margin_ = linalg::Matrix<float>{};
    info.num_row_ = 0;
    predictor::InitOutPredictions(ctx, info, &predictions, model);
    predictor::AddIntercept(ctx, info, predictions, &predictions, model);
    EXPECT_TRUE(predictions.Empty());
  }
}

void TestBasic(DMatrix *dmat, Context const *ctx) {
  size_t const kCols = dmat->Info().num_col_;

  LearnerModelState mparam{MakeMP(kCols, .0, 1, ctx->Device())};

  std::unique_ptr<gbm::GBTreeModel> p_model = CreateTestModel(&mparam, ctx);
  auto const &model = *p_model;

  // Test predict batch
  HostDeviceVector<float> out_predictions;
  predictor::InitOutPredictions(ctx, dmat->Info(), &out_predictions, model);
  common::DispatchKernel<predictor::PredictBatchKernel>(ctx, dmat, &out_predictions, model, 0, 0,
                                                        nullptr);

  std::vector<float> &out_predictions_h = out_predictions.HostVector();
  for (size_t i = 0; i < out_predictions.Size(); i++) {
    ASSERT_EQ(out_predictions_h[i], 1.5);
  }

  // Test predict leaf
  HostDeviceVector<float> leaf_out_predictions;
  common::DispatchKernel<predictor::PredictLeafKernel>(ctx, dmat, &leaf_out_predictions, model, 0);
  auto const &h_leaf_out_predictions = leaf_out_predictions.ConstHostVector();
  for (auto v : h_leaf_out_predictions) {
    ASSERT_EQ(v, 0);
  }

  std::vector<HostDeviceVector<bst_node_t>> leaf_ids(1);
  leaf_ids.front().SetDevice(ctx->Device());
  leaf_ids.front().Resize(h_leaf_out_predictions.size());
  auto &h_leaf_ids = leaf_ids.front().HostVector();
  for (std::size_t i = 0; i < h_leaf_out_predictions.size(); ++i) {
    h_leaf_ids[i] = tree::SamplePosition::Encode(static_cast<bst_node_t>(h_leaf_out_predictions[i]),
                                                 i % 2 == 0);
  }
  std::vector<RegTree const *> trees{model.trees.front().get()};
  HostDeviceVector<float> from_leaf_ids;
  predictor::InitOutPredictions(ctx, dmat->Info(), &from_leaf_ids, model);
  auto from_leaf_view = linalg::MakeTensorView(ctx, &from_leaf_ids, dmat->Info().num_row_,
                                               model.learner_model_state->OutputLength());
  common::DispatchKernel<predictor::PredictFromLeafIdsKernel>(ctx, common::Span{leaf_ids},
                                                              common::Span{trees}, from_leaf_view);
  auto const &h_from_leaf_ids = from_leaf_ids.ConstHostVector();
  ASSERT_EQ(h_from_leaf_ids.size(), out_predictions_h.size());
  for (std::size_t i = 0; i < h_from_leaf_ids.size(); ++i) {
    ASSERT_EQ(h_from_leaf_ids[i], out_predictions_h[i]);
  }

  // Leaf-id prediction increments an existing output, including sampled-out rows.
  from_leaf_view = linalg::MakeTensorView(ctx, &from_leaf_ids, dmat->Info().num_row_,
                                          model.learner_model_state->OutputLength());
  common::DispatchKernel<predictor::PredictFromLeafIdsKernel>(ctx, common::Span{leaf_ids},
                                                              common::Span{trees}, from_leaf_view);
  for (auto value : from_leaf_ids.ConstHostVector()) {
    ASSERT_EQ(value, 3.0f);
  }
}

void TestBatchPredictionWithWeights(Context const *ctx) {
  size_t constexpr kRows = 5, kCols = 5;
  auto dmat = RandomDataGenerator(kRows, kCols, 0).GenerateDMatrix();

  LearnerModelState mparam{MakeMP(kCols, .0, 1, ctx->Device())};
  auto model = std::make_unique<gbm::GBTreeModel>(&mparam, ctx);
  {
    std::vector<std::unique_ptr<RegTree>> trees;
    trees.push_back(std::make_unique<RegTree>());
    (*trees.back())[0].SetLeaf(1.5f);
    (*trees.back()).Stat(0).sum_hess = 1.0f;
    model->CommitModelGroup(std::move(trees), 0);
  }
  {
    std::vector<std::unique_ptr<RegTree>> trees;
    trees.push_back(std::make_unique<RegTree>());
    (*trees.back())[0].SetLeaf(2.0f);
    (*trees.back()).Stat(0).sum_hess = 1.0f;
    model->CommitModelGroup(std::move(trees), 0);
  }
  model->weight_drop = {0.5f, 2.0f};

  HostDeviceVector<float> weighted_predictions;
  predictor::InitOutPredictions(ctx, dmat->Info(), &weighted_predictions, *model);
  common::DispatchKernel<predictor::PredictBatchKernel>(ctx, dmat.get(), &weighted_predictions,
                                                        *model, 0, 0, nullptr);

  auto const &h_predt = weighted_predictions.ConstHostVector();
  for (auto v : h_predt) {
    ASSERT_EQ(v, 4.75f);
  }

  HostDeviceVector<float> ranged_predictions;
  predictor::InitOutPredictions(ctx, dmat->Info(), &ranged_predictions, *model);
  common::DispatchKernel<predictor::PredictBatchKernel>(ctx, dmat.get(), &ranged_predictions,
                                                        *model, 1, 2, nullptr);

  auto const &h_ranged = ranged_predictions.ConstHostVector();
  for (auto v : h_ranged) {
    ASSERT_EQ(v, 4.0f);
  }

  std::vector<float> override_weights{2.0f, 0.5f};
  HostDeviceVector<float> override_predictions;
  predictor::InitOutPredictions(ctx, dmat->Info(), &override_predictions, *model);
  common::DispatchKernel<predictor::PredictBatchKernel>(ctx, dmat.get(), &override_predictions,
                                                        *model, 0, 1, &override_weights);
  common::DispatchKernel<predictor::PredictBatchKernel>(ctx, dmat.get(), &override_predictions,
                                                        *model, 1, 2, &override_weights);
  for (auto v : override_predictions.ConstHostVector()) {
    ASSERT_EQ(v, 4.0f);
  }
  EXPECT_EQ(model->weight_drop, (std::vector<float>{0.5f, 2.0f}));

  // Summing these leaves before adding the base prediction changes the rounding.
  // Accumulate onto the base prediction, as incremental training does.
  std::vector<float> small_weights{2.0e-8f, 1.5e-8f};
  HostDeviceVector<float> small_predictions;
  predictor::InitOutPredictions(ctx, dmat->Info(), &small_predictions, *model);
  small_predictions.Fill(1.0f);
  common::DispatchKernel<predictor::PredictBatchKernel>(ctx, dmat.get(), &small_predictions, *model,
                                                        0, 0, &small_weights);
  for (auto v : small_predictions.ConstHostVector()) {
    ASSERT_EQ(v, 1.0f);
  }
}

void TestInplacePredictionWithWeights(Context const *ctx) {
  size_t constexpr kRows = 5, kCols = 5;
  HostDeviceVector<float> data(kRows * kCols);

  LearnerModelState mparam{MakeMP(kCols, .0, 1, ctx->Device())};
  auto model = std::make_unique<gbm::GBTreeModel>(&mparam, ctx);
  {
    std::vector<std::unique_ptr<RegTree>> trees;
    trees.push_back(std::make_unique<RegTree>());
    (*trees.back())[0].SetLeaf(1.5f);
    (*trees.back()).Stat(0).sum_hess = 1.0f;
    model->CommitModelGroup(std::move(trees), 0);
  }
  {
    std::vector<std::unique_ptr<RegTree>> trees;
    trees.push_back(std::make_unique<RegTree>());
    (*trees.back())[0].SetLeaf(2.0f);
    (*trees.back()).Stat(0).sum_hess = 1.0f;
    model->CommitModelGroup(std::move(trees), 0);
  }
  model->weight_drop = {0.5f, 2.0f};

  if (ctx->IsCUDA()) {
    data.SetDevice(ctx->Device());
    data.ConstDeviceSpan();
  }
  auto array = GetArrayInterface(&data, kRows, kCols);
  std::string array_str;
  Json::Dump(array, &array_str);
  auto proxy = std::shared_ptr<DMatrix>(new data::DMatrixProxy{});
  if (ctx->IsCUDA()) {
    dynamic_cast<data::DMatrixProxy *>(proxy.get())->SetCudaArray(array_str.c_str());
  } else {
    dynamic_cast<data::DMatrixProxy *>(proxy.get())->SetArray(array_str.c_str());
  }

  HostDeviceVector<float> weighted_predictions;
  ASSERT_TRUE(common::DispatchKernel<predictor::InplacePredictKernel>(
      ctx, proxy, *model, std::numeric_limits<float>::quiet_NaN(), &weighted_predictions, 0, 0));
  auto const &h_predt = weighted_predictions.ConstHostVector();
  for (auto v : h_predt) {
    ASSERT_EQ(v, 4.75f);
  }

  HostDeviceVector<float> ranged_predictions;
  ASSERT_TRUE(common::DispatchKernel<predictor::InplacePredictKernel>(
      ctx, proxy, *model, std::numeric_limits<float>::quiet_NaN(), &ranged_predictions, 1, 2));
  auto const &h_ranged = ranged_predictions.ConstHostVector();
  for (auto v : h_ranged) {
    ASSERT_EQ(v, 4.0f);
  }

  if (ctx->IsCPU()) {
    // An unregistered backend must use CPU data and a CPU context for initialization.
    Context fallback_ctx;
    fallback_ctx.UpdateAllowUnknown(Args{{"device", "sycl"}});
    HostDeviceVector<float> fallback_predictions;
    ASSERT_TRUE(common::DispatchKernel<predictor::InplacePredictKernel>(
        &fallback_ctx, proxy, *model, std::numeric_limits<float>::quiet_NaN(),
        &fallback_predictions, 0, 0));
    EXPECT_TRUE(fallback_predictions.Device().IsCPU());
    EXPECT_EQ(fallback_predictions.ConstHostVector(), h_predt);
  } else if (ctx->IsCUDA()) {
    // A supported backend still reports an adapter it cannot handle to the caller.
    auto cpu_ctx = ctx->MakeCPU();
    HostDeviceVector<float> unsupported_predictions;
    EXPECT_FALSE(common::DispatchKernel<predictor::InplacePredictKernel>(
        &cpu_ctx, proxy, *model, std::numeric_limits<float>::quiet_NaN(), &unsupported_predictions,
        0, 0));
  }
}

TEST(Predictor, PredictionCache) {
  size_t constexpr kRows = 16, kCols = 4;

  gbm::PredictionContainer container;
  DMatrix *m;
  // Add a cache that is immediately expired.
  auto add_cache = [&]() {
    auto p_dmat = RandomDataGenerator(kRows, kCols, 0).GenerateDMatrix();
    container.Cache(p_dmat, DeviceOrd::CPU());
    m = p_dmat.get();
  };

  add_cache();
  ASSERT_EQ(container.Container().size(), 0ul);
  add_cache();
  EXPECT_ANY_THROW(container.Entry(m));
}

void TestTrainingPrediction(Context const *ctx, size_t rows, size_t bins,
                            std::shared_ptr<DMatrix> p_full, std::shared_ptr<DMatrix> p_hist) {
  size_t constexpr kCols = 16;
  size_t constexpr kClasses = 3;
  size_t constexpr kIters = 3;

  std::unique_ptr<Learner> learner;

  p_hist->Info().labels.Reshape(rows, 1);
  auto &h_label = p_hist->Info().labels.Data()->HostVector();

  for (size_t i = 0; i < rows; ++i) {
    h_label[i] = i % kClasses;
  }

  learner.reset(Learner::Create({}));
  learner->Configure(Args{{"objective", "multi:softprob"},
                          {"num_feature", std::to_string(kCols)},
                          {"num_class", std::to_string(kClasses)},
                          {"max_bin", std::to_string(bins)},
                          {"device", ctx->DeviceName()}});
  learner->Configure();

  for (size_t i = 0; i < kIters; ++i) {
    learner->UpdateOneIter(i, p_hist);
  }

  Json model{Object{}};
  learner->SaveModel(&model);

  learner.reset(Learner::Create({}));
  learner->LoadModel(model);
  learner->Configure({{"device", ctx->DeviceName()}});
  learner->Configure();

  HostDeviceVector<float> from_full;
  learner->Predict(p_full, false, &from_full, 0, 0);

  HostDeviceVector<float> from_hist;
  learner->Predict(p_hist, false, &from_hist, 0, 0);

  for (size_t i = 0; i < rows; ++i) {
    EXPECT_NEAR(from_hist.ConstHostVector()[i], from_full.ConstHostVector()[i], kRtEps);
  }
}

void TestInplacePrediction(Context const *ctx, std::shared_ptr<DMatrix> x, bst_idx_t rows,
                           bst_feature_t cols) {
  std::size_t constexpr kClasses{4};
  auto gen = RandomDataGenerator{rows, cols, 0.5}.Device(ctx->Device()).Classes(kClasses);
  std::shared_ptr<DMatrix> m = gen.GenerateDMatrix(true);

  std::unique_ptr<Learner> learner{Learner::Create({m})};

  learner->Configure({{"num_parallel_tree", "4"}});
  learner->Configure({{"num_class", std::to_string(kClasses)}});
  learner->Configure({{"seed", "0"}});
  learner->Configure({{"subsample", "0.5"}});
  learner->Configure({{"tree_method", "hist"}});
  for (int32_t it = 0; it < 4; ++it) {
    learner->UpdateOneIter(it, m);
  }

  learner->Configure({{"device", ctx->DeviceName()}});
  learner->Configure();

  HostDeviceVector<float> *p_out_predictions_0{nullptr};
  learner->InplacePredict(x, PredictionType::kMargin, std::numeric_limits<float>::quiet_NaN(),
                          &p_out_predictions_0, 0, 2);
  CHECK(p_out_predictions_0);
  HostDeviceVector<float> predict_0(p_out_predictions_0->Size());
  predict_0.Copy(*p_out_predictions_0);

  HostDeviceVector<float> *p_out_predictions_1{nullptr};
  learner->InplacePredict(x, PredictionType::kMargin, std::numeric_limits<float>::quiet_NaN(),
                          &p_out_predictions_1, 2, 4);
  CHECK(p_out_predictions_1);
  HostDeviceVector<float> predict_1(p_out_predictions_1->Size());
  predict_1.Copy(*p_out_predictions_1);

  HostDeviceVector<float> *p_out_predictions{nullptr};
  learner->InplacePredict(x, PredictionType::kMargin, std::numeric_limits<float>::quiet_NaN(),
                          &p_out_predictions, 0, 4);

  auto &h_pred = p_out_predictions->HostVector();
  auto &h_pred_0 = predict_0.HostVector();
  auto &h_pred_1 = predict_1.HostVector();

  Json config{Object{}};
  learner->SaveConfig(&config);
  auto base_score = GetBaseScore(config);

  ASSERT_EQ(h_pred.size(), rows * kClasses);
  ASSERT_EQ(h_pred.size(), h_pred_0.size());
  ASSERT_EQ(h_pred.size(), h_pred_1.size());
  for (size_t i = 0; i < h_pred.size(); ++i) {
    // Need to remove the global bias here.
    auto j = i % kClasses;
    ASSERT_NEAR(h_pred[i], h_pred_0[i] + h_pred_1[i] - base_score.at(j), kRtEps);
  }

  learner->Configure({{"device", "cpu"}});
  learner->Configure();
}

namespace {
std::unique_ptr<Learner> LearnerForTest(Context const *ctx, std::shared_ptr<DMatrix> dmat,
                                        size_t iters, size_t forest = 1) {
  std::unique_ptr<Learner> learner{Learner::Create({dmat})};
  learner->Configure(Args{{"num_parallel_tree", std::to_string(forest)},
                          {"device", ctx->IsSycl() ? "cpu" : ctx->DeviceName()}});
  for (size_t i = 0; i < iters; ++i) {
    learner->UpdateOneIter(i, dmat);
  }

  return learner;
}

void VerifyPredictionWithLesserFeatures(Learner *learner, bst_idx_t kRows,
                                        std::shared_ptr<DMatrix> m_test,
                                        std::shared_ptr<DMatrix> m_invalid) {
  HostDeviceVector<float> prediction;
  Json config{Object()};
  learner->SaveConfig(&config);

  learner->Predict(m_test, false, &prediction, 0, 0);
  ASSERT_EQ(prediction.Size(), kRows);

  ASSERT_THROW({ learner->Predict(m_invalid, false, &prediction, 0, 0); }, dmlc::Error);
}

}  // anonymous namespace

void TestPredictionWithLesserFeatures(Context const *ctx) {
  size_t constexpr kRows = 256, kTrainCols = 256, kTestCols = 4, kIters = 4;
  auto m_train = RandomDataGenerator(kRows, kTrainCols, 0.5).GenerateDMatrix(true);
  auto learner = LearnerForTest(ctx, m_train, kIters);
  auto m_test = RandomDataGenerator(kRows, kTestCols, 0.5).GenerateDMatrix(false);
  auto m_invalid = RandomDataGenerator(kRows, kTrainCols + 1, 0.5).GenerateDMatrix(false);
  VerifyPredictionWithLesserFeatures(learner.get(), kRows, m_test, m_invalid);
}

void TestPredictionDeviceAccess() {
  Context ctx;
  size_t constexpr kRows = 256, kTrainCols = 256, kTestCols = 4, kIters = 4;
  auto m_train = RandomDataGenerator(kRows, kTrainCols, 0.5).GenerateDMatrix(true);
  auto m_test = RandomDataGenerator(kRows, kTestCols, 0.5).GenerateDMatrix(false);
  auto learner = LearnerForTest(&ctx, m_train, kIters);

  HostDeviceVector<float> from_cpu;
  {
    ASSERT_TRUE(from_cpu.Device().IsCPU());
    Context cpu_ctx;
    learner->Configure({{"device", cpu_ctx.DeviceName()}});
    learner->Predict(m_test, false, &from_cpu, 0, 0);
    ASSERT_TRUE(from_cpu.HostCanWrite());
    ASSERT_FALSE(from_cpu.DeviceCanRead());
  }

#if defined(XGBOOST_USE_CUDA)
  HostDeviceVector<float> from_cuda;
  {
    Context cuda_ctx = MakeCUDACtx(0);
    learner->Configure({{"device", cuda_ctx.DeviceName()}});
    learner->Predict(m_test, false, &from_cuda, 0, 0);
    ASSERT_EQ(from_cuda.Device(), DeviceOrd::CUDA(0));
    ASSERT_TRUE(from_cuda.DeviceCanWrite());
    ASSERT_FALSE(from_cuda.HostCanRead());
  }

  auto const &h_cpu = from_cpu.ConstHostVector();
  auto const &h_gpu = from_cuda.ConstHostVector();
  for (size_t i = 0; i < h_cpu.size(); ++i) {
    ASSERT_NEAR(h_cpu[i], h_gpu[i], kRtEps);
  }
  // Both training and inference must use the configured device, even with a cold cache.
  Json saved_model{Object{}};
  learner->SaveModel(&saved_model);
  HostDeviceVector<float> training_predictions;
  HostDeviceVector<float> inference_predictions;
  for (bool training : {true, false}) {
    auto host_data = RandomDataGenerator(kRows, kTrainCols, 0.5).Seed(0).GenerateDMatrix(false);
    auto const &page = *host_data->GetBatches<SparsePage>().begin();
    ASSERT_FALSE(page.data.DeviceCanRead());
    std::unique_ptr<Learner> restored{Learner::Create({})};
    restored->LoadModel(saved_model);
    restored->Configure({{"device", "cuda:0"}});
    auto *predictions = training ? &training_predictions : &inference_predictions;
    restored->Predict(host_data, true, predictions, 0, 0, training);
    EXPECT_TRUE(page.data.DeviceCanRead());
    EXPECT_EQ(predictions->Device(), DeviceOrd::CUDA(0));
  }
  auto const &h_training = training_predictions.ConstHostVector();
  auto const &h_inference = inference_predictions.ConstHostVector();
  ASSERT_EQ(h_training.size(), h_inference.size());
  for (std::size_t i = 0; i < h_training.size(); ++i) {
    EXPECT_NEAR(h_training[i], h_inference[i], kRtEps);
  }
#endif  // defined(XGBOOST_USE_CUDA)
}

void GBTreeModelForTest(gbm::GBTreeModel *model, uint32_t split_ind, bst_cat_t split_cat,
                        float left_weight, float right_weight) {
  HostDeviceVector<float> out_predictions;

  std::vector<std::unique_ptr<RegTree>> trees;
  trees.push_back(std::unique_ptr<RegTree>(new RegTree));
  auto &p_tree = trees.front();

  std::vector<uint32_t> split_cats(LBitField32::ComputeStorageSize(split_cat));
  LBitField32 cats_bits(split_cats);
  cats_bits.Set(split_cat);

  p_tree->Expand({{0, split_ind, 0.0f, true, split_cats},
                  {1.5f, 2.2f},
                  {left_weight, 7.0f},
                  {right_weight, 9.0f},
                  3.0f});
  p_tree->FinalizeLeaves(1.0f);
  model->CommitModelGroup(std::move(trees), 0);
}

void TestCategoricalPrediction(bool use_gpu) {
  Context ctx;
  if (use_gpu) {
    ctx = MakeCUDACtx(curt::AllVisibleGPUs() == 1 ? 0 : collective::GetRank());
  }
  size_t constexpr kCols = 10;
  HostDeviceVector<float> out_predictions;

  LearnerModelState mparam{MakeMP(kCols, .5, 1, ctx.Device())};
  uint32_t split_ind = 3;
  bst_cat_t split_cat = 4;
  float left_weight = 1.3f;
  float right_weight = 1.7f;

  gbm::GBTreeModel model(&mparam, &ctx);
  GBTreeModelForTest(&model, split_ind, split_cat, left_weight, right_weight);

  std::vector<float> row(kCols);
  row[split_ind] = split_cat;
  auto m = GetDMatrixFromData(row, 1, kCols);

  std::vector<FeatureType> types(10, FeatureType::kCategorical);
  m->Info().feature_types.HostVector() = types;

  predictor::InitOutPredictions(&ctx, m->Info(), &out_predictions, model);
  common::DispatchKernel<predictor::PredictBatchKernel>(&ctx, m.get(), &out_predictions, model, 0,
                                                        0, nullptr);
  predictor::AddIntercept(&ctx, m->Info(), out_predictions, &out_predictions, model);
  auto score = mparam.BaseScore(DeviceOrd::CPU())(0);
  ASSERT_EQ(out_predictions.Size(), 1ul);
  ASSERT_EQ(out_predictions.HostVector()[0],
            right_weight + score);  // go to right for matching cat

  row[split_ind] = split_cat + 1;
  m = GetDMatrixFromData(row, 1, kCols);

  predictor::InitOutPredictions(&ctx, m->Info(), &out_predictions, model);
  common::DispatchKernel<predictor::PredictBatchKernel>(&ctx, m.get(), &out_predictions, model, 0,
                                                        0, nullptr);
  predictor::AddIntercept(&ctx, m->Info(), out_predictions, &out_predictions, model);
  ASSERT_EQ(out_predictions.HostVector()[0], left_weight + score);
}

void TestCategoricalPredictLeaf(Context const *ctx) {
  size_t constexpr kCols = 10;
  HostDeviceVector<float> out_predictions;

  LearnerModelState mparam{MakeMP(kCols, .5, 1, ctx->Device())};

  uint32_t split_ind = 3;
  bst_cat_t split_cat = 4;
  float left_weight = 1.3f;
  float right_weight = 1.7f;

  gbm::GBTreeModel model(&mparam, ctx);
  GBTreeModelForTest(&model, split_ind, split_cat, left_weight, right_weight);

  std::vector<float> row(kCols);
  row[split_ind] = split_cat;
  auto m = GetDMatrixFromData(row, 1, kCols);

  common::DispatchKernel<predictor::PredictLeafKernel>(ctx, m.get(), &out_predictions, model, 0);
  CHECK_EQ(out_predictions.Size(), 1);
  // go to left if it doesn't match the category, otherwise right.
  ASSERT_EQ(out_predictions.HostVector()[0], 2);

  row[split_ind] = split_cat + 1;
  m = GetDMatrixFromData(row, 1, kCols);

  common::DispatchKernel<predictor::PredictLeafKernel>(ctx, m.get(), &out_predictions, model, 0);
  ASSERT_EQ(out_predictions.HostVector()[0], 1);
}

void TestIterationRange(Context const *ctx) {
  size_t constexpr kRows = 1000, kCols = 20, kClasses = 4, kForest = 3, kIters = 10;
  auto dmat = RandomDataGenerator(kRows, kCols, 0)
                  .Device(ctx->Device())
                  .Classes(kClasses)
                  .GenerateDMatrix(true);
  auto learner = LearnerForTest(ctx, dmat, kIters, kForest);

  bool bound = false;
  bst_layer_t lend{3};
  std::unique_ptr<Learner> sliced{learner->Slice(0, lend, 1, &bound)};
  ASSERT_FALSE(bound);

  HostDeviceVector<float> out_predt_sliced;
  HostDeviceVector<float> out_predt_ranged;

  {
    sliced->Predict(dmat, true, &out_predt_sliced, 0, 0, false, false, false, false, false);
    learner->Predict(dmat, true, &out_predt_ranged, 0, lend, false, false, false, false, false);

    auto const &h_sliced = out_predt_sliced.HostVector();
    auto const &h_range = out_predt_ranged.HostVector();
    ASSERT_EQ(h_sliced.size(), h_range.size());
    ASSERT_EQ(h_sliced, h_range);
  }

  // Leaf
  {
    sliced->Predict(dmat, false, &out_predt_sliced, 0, 0, false, true, false, false, false);
    learner->Predict(dmat, false, &out_predt_ranged, 0, lend, false, true, false, false, false);
    auto const &h_sliced = out_predt_sliced.HostVector();
    auto const &h_range = out_predt_ranged.HostVector();
    ASSERT_EQ(h_sliced.size(), h_range.size());
    ASSERT_EQ(h_sliced, h_range);
  }
}
void TestSparsePrediction(Context const *ctx, float sparsity) {
  size_t constexpr kRows = 512, kCols = 128, kIters = 4;
  auto Xy = RandomDataGenerator(kRows, kCols, sparsity).GenerateDMatrix(true);
  auto learner = LearnerForTest(ctx, Xy, kIters);

  HostDeviceVector<float> sparse_predt;

  Json model{Object{}};
  learner->SaveModel(&model);

  learner.reset(Learner::Create({Xy}));
  learner->LoadModel(model);
  learner->Configure({{"device", ctx->DeviceName()}});
  learner->Configure();
  if (!ctx->IsCPU()) {
    learner->Configure({{"tree_method", "hist"}});
    learner->Configure({{"device", ctx->Device().Name()}});
  }
  learner->Predict(Xy, false, &sparse_predt, 0, 0);

  HostDeviceVector<float> with_nan(kRows * kCols, std::numeric_limits<float>::quiet_NaN());
  auto &h_with_nan = with_nan.HostVector();
  for (auto const &page : Xy->GetBatches<SparsePage>()) {
    auto batch = page.GetView();
    for (size_t i = 0; i < batch.Size(); ++i) {
      auto row = batch[i];
      for (auto e : row) {
        h_with_nan[i * kCols + e.index] = e.fvalue;
      }
    }
  }

  learner->Configure({{"tree_method", "hist"}});
  learner->Configure({{"device", "cpu"}});
  // Xcode_12.4 doesn't compile with `std::make_shared`.
  auto dense = std::shared_ptr<DMatrix>(new data::DMatrixProxy{});
  auto array_interface = GetArrayInterface(&with_nan, kRows, kCols);
  std::string arr_str;
  Json::Dump(array_interface, &arr_str);
  dynamic_cast<data::DMatrixProxy *>(dense.get())->SetArray(arr_str.data());
  HostDeviceVector<float> *p_dense_predt;
  learner->InplacePredict(dense, PredictionType::kValue, std::numeric_limits<float>::quiet_NaN(),
                          &p_dense_predt, 0, 0);

  auto const &dense_predt = *p_dense_predt;
  if (ctx->IsCPU()) {
    ASSERT_EQ(dense_predt.HostVector(), sparse_predt.HostVector());
  } else {
    auto const &h_dense = dense_predt.HostVector();
    auto const &h_sparse = sparse_predt.HostVector();
    ASSERT_EQ(h_dense.size(), h_sparse.size());
    for (size_t i = 0; i < h_dense.size(); ++i) {
      ASSERT_FLOAT_EQ(h_dense[i], h_sparse[i]);
    }
  }
}
void TestVectorLeafPrediction(Context const *ctx) {
  size_t constexpr kRows = 5;
  size_t constexpr kCols = 5;

  LearnerModelState mparam{static_cast<bst_feature_t>(kCols),
                           linalg::Vector<float>{{0.5}, {1}, ctx->Device()}, 1, 3,
                           MultiStrategy::kMultiOutputTree};

  std::vector<std::unique_ptr<RegTree>> trees;
  trees.emplace_back(new RegTree{mparam.LeafLength(), mparam.num_feature});

  std::vector<float> p_w(mparam.LeafLength(), 0.0f);
  std::vector<float> l_w(mparam.LeafLength(), 1.0f);
  std::vector<float> r_w(mparam.LeafLength(), 2.0f);

  auto &tree = trees.front();
  tree->SetRoot(linalg::MakeVec(p_w.data(), p_w.size()), /*sum_hess=*/1.0f);
  Context tree_ctx;
  xgboost::tree::ExpandBatch batch;
  batch.push_back({{0, 1, 2.0f, true}, {p_w, 1.0}, {l_w, 0.6f}, {r_w, 0.4f}, 0.5f});
  tree->Expand(&tree_ctx, batch);
  tree->FinalizeLeaves(1.0f);
  ASSERT_TRUE(tree->IsMultiTarget());
  ASSERT_TRUE(mparam.IsVectorLeaf());

  gbm::GBTreeModel model{&mparam, ctx};
  model.CommitModelGroup(std::move(trees), 0);

  auto test_batch = [&](float expected, HostDeviceVector<float> const *p_data) {
    auto p_fmat = GetDMatrixFromData(p_data->ConstHostVector(), kRows, kCols);
    HostDeviceVector<float> predt_cache;
    predictor::InitOutPredictions(ctx, p_fmat->Info(), &predt_cache, model);
    ASSERT_EQ(predt_cache.Size(), kRows * mparam.LeafLength());
    common::DispatchKernel<predictor::PredictBatchKernel>(ctx, p_fmat.get(), &predt_cache, model, 0,
                                                          1, nullptr);
    predictor::AddIntercept(ctx, p_fmat->Info(), predt_cache, &predt_cache, model);
    auto const &h_predt = predt_cache.HostVector();
    for (auto v : h_predt) {
      ASSERT_EQ(v, expected);
    }
  };
  auto test_inplace = [&](float expected, HostDeviceVector<float> const *p_data) {
    HostDeviceVector<float> predt_cache;
    std::shared_ptr<DMatrix> p_fmat = GetDMatrixFromData(p_data->ConstHostVector(), kRows, kCols);
    predictor::InitOutPredictions(ctx, p_fmat->Info(), &predt_cache, model);
    if (ctx->IsCUDA()) {
      // pull data to device.
      p_data->SetDevice(ctx->Device());
      p_data->ConstDeviceSpan();
    }
    auto arr = GetArrayInterface(p_data, kRows, kCols);
    std::string str;
    Json::Dump(arr, &str);
    auto proxy = std::shared_ptr<DMatrix>(new data::DMatrixProxy{});
    if (ctx->IsCUDA()) {
      dynamic_cast<data::DMatrixProxy *>(proxy.get())->SetCudaArray(str.c_str());
    } else {
      dynamic_cast<data::DMatrixProxy *>(proxy.get())->SetArray(str.c_str());
    }
    common::DispatchKernel<predictor::InplacePredictKernel>(
        ctx, proxy, model, std::numeric_limits<float>::quiet_NaN(), &predt_cache, 0, 1);
    auto const &h_predt = predt_cache.HostVector();
    for (auto v : h_predt) {
      ASSERT_EQ(v, expected);
    }
  };
  auto test_ghist = [&](float expected, HostDeviceVector<float> *p_data) {
    // ghist
    HostDeviceVector<float> predt_cache;
    auto &h_data = p_data->HostVector();
    // give it at least two bins, otherwise the histogram cuts only have min and max values.
    for (std::size_t i = 0; i < kCols; ++i) {
      h_data[i] = 1.0;
    }
    auto p_fmat = GetDMatrixFromData(p_data->ConstHostVector(), kRows, kCols);

    predictor::InitOutPredictions(ctx, p_fmat->Info(), &predt_cache, model);

    std::unique_ptr<ArrayIterForTest> iter;
    if (ctx->IsCUDA()) {
      iter.reset(new CudaArrayIterForTest{ctx, *p_data, kRows, static_cast<bst_feature_t>(kCols),
                                          static_cast<std::size_t>(1)});
    } else {
      iter.reset(new NumpyArrayIterForTest{ctx, *p_data, kRows, static_cast<bst_feature_t>(kCols),
                                           static_cast<std::size_t>(1)});
    }

    p_fmat =
        std::make_shared<data::IterativeDMatrix>(iter.get(), iter->Proxy(), nullptr, Reset, Next,
                                                 std::numeric_limits<float>::quiet_NaN(), 0, 256);

    predictor::InitOutPredictions(ctx, p_fmat->Info(), &predt_cache, model);
    common::DispatchKernel<predictor::PredictBatchKernel>(ctx, p_fmat.get(), &predt_cache, model, 0,
                                                          1, nullptr);
    predictor::AddIntercept(ctx, p_fmat->Info(), predt_cache, &predt_cache, model);
    auto const &h_predt = predt_cache.HostVector();
    // the smallest v uses the min_value from histogram cuts, which leads to a left leaf
    // during prediction.
    for (std::size_t i = 5; i < h_predt.size(); ++i) {
      ASSERT_EQ(h_predt[i], expected) << i;
    }
  };

  // go to right
  auto mt_tree = model.trees.front()->HostMtView();
  HostDeviceVector<float> data(kRows * kCols, mt_tree.SplitCond(RegTree::kRoot) + 1.0);
  test_batch(2.5, &data);
  test_inplace(2.5, &data);
  test_ghist(2.5, &data);

  // go to left
  data.HostVector().assign(data.Size(), mt_tree.SplitCond(RegTree::kRoot) - 1.0);
  test_batch(1.5, &data);
  test_inplace(1.5, &data);
  test_ghist(1.5, &data);
}

}  // namespace xgboost
