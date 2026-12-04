/**
 * Copyright 2020-2026, XGBoost contributors
 */
#include <gtest/gtest.h>
#include <thrust/host_vector.h>

#include "../../../../src/tree/gpu_hist/evaluate_splits.cuh"
#include "../../helpers.h"
#include "../test_evaluate_splits.h"  // TestPartitionBasedSplit

namespace xgboost::tree {
namespace {
auto ZeroParam() {
  auto args = Args{{"min_child_weight", "0"}, {"lambda", "0"}};
  TrainParam tparam;
  tparam.UpdateAllowUnknown(args);
  return tparam;
}

GradientQuantiserGroup DummyRoundingFactor(Context const* ctx) {
  thrust::device_vector<GradientPair> gpair(1);
  gpair[0] = {1000.f, 1000.f};  // Tests should not exceed sum of 1000
  return GradientQuantiserGroup{ctx, linalg::MakeVec(ctx->Device(), dh::ToSpan(gpair))};
}

EvaluateSplitSharedInputs ResetEvaluator(Context const* ctx, GPUHistEvaluator* evaluator,
                                         TrainParam const& param,
                                         GradientQuantiserGroup const& quantiser,
                                         common::HistogramCuts const& cuts,
                                         common::Span<FeatureType const> feature_types,
                                         bst_feature_t max_active_feature) {
  auto segments = cuts.cut_ptrs_.ConstDeviceSpan();
  auto n_bins = static_cast<bst_bin_t>(cuts.TotalBins());
  evaluator->Reset(ctx, segments, n_bins, feature_types, cuts.HasCategorical(), param, 1);
  auto cat_size =
      cuts.HasCategorical()
          ? common::CatBitField::ComputeStorageSize(common::AsCat(cuts.MaxCategory()) + 1)
          : 0;
  return {quantiser.DeviceSpan(), segments,        cuts.cut_values_.ConstDevicePointer(),
          feature_types,          cat_size,        n_bins,
          max_active_feature,     EvalParam{param}};
}

void CopyToHost(Context const* ctx, GPUHistEvaluator* evaluator, bst_node_t first,
                bst_node_t last) {
  evaluator->CopyToHost(ctx, first, last);
  ctx->CUDACtx()->Stream().Sync();
}
}  // anonymous namespace

thrust::device_vector<GradientPairInt64> ConvertToInteger(Context const* ctx,
                                                          std::vector<GradientPairPrecise> x) {
  auto r = DummyRoundingFactor(ctx);
  std::vector<GradientPairInt64> y(x.size());
  for (std::size_t i = 0; i < x.size(); i++) {
    y[i] = r[0].ToFixedPoint(GradientPair(x[i]));
  }
  return y;
}

TEST_F(TestCategoricalSplitWithMissing, GPUHistEvaluator) {
  auto ctx = MakeCUDACtx(0);
  thrust::device_vector<bst_feature_t> feature_set = std::vector<bst_feature_t>{0};
  cuts_.cut_ptrs_.SetDevice(ctx.Device());
  cuts_.cut_values_.SetDevice(ctx.Device());
  thrust::device_vector<GradientPairInt64> feature_histogram{
      ConvertToInteger(&ctx, feature_histogram_)};

  dh::device_vector<FeatureType> feature_types(feature_set.size(), FeatureType::kCategorical);
  auto d_feature_types = dh::ToSpan(feature_types);
  auto quantiser = DummyRoundingFactor(&ctx);
  dh::device_vector<GradientPairInt64> d_parent_sum(1, quantiser[0].ToFixedPoint(parent_sum_));
  EvaluateSplitInputs input{1, 0, dh::ToSpan(d_parent_sum), dh::ToSpan(feature_set),
                            dh::ToSpan(feature_histogram)};
  GPUHistEvaluator evaluator;
  auto shared_inputs = ResetEvaluator(&ctx, &evaluator, param_, quantiser, cuts_, d_feature_types,
                                      feature_set.size());

  DeviceSplitCandidate result = evaluator.EvaluateSingleSplit(&ctx, input, shared_inputs).split;

  ASSERT_EQ(result.thresh, 1);
  this->CheckResult(result.loss_chg, result.findex, result.fvalue, result.is_cat,
                    result.dir == kLeftDir, quantiser[0].ToFloatingPoint(result.left_sum),
                    quantiser[0].ToFloatingPoint(result.right_sum));
}

TEST(GpuHist, PartitionBasic) {
  auto ctx = MakeCUDACtx(0);
  TrainParam tparam = ZeroParam();
  tparam.max_cat_to_onehot = 0;

  common::HistogramCuts cuts{1};
  cuts.cut_values_.HostVector() = std::vector<float>{0.0, 1.0, 2.0};
  cuts.cut_ptrs_.HostVector() = std::vector<uint32_t>{0, 3};
  cuts.cut_ptrs_.SetDevice(ctx.Device());
  cuts.cut_values_.SetDevice(ctx.Device());
  thrust::device_vector<bst_feature_t> feature_set = std::vector<bst_feature_t>{0};

  dh::device_vector<FeatureType> feature_types(feature_set.size(), FeatureType::kCategorical);
  common::Span<FeatureType> d_feature_types;
  auto max_cat =
      *std::max_element(cuts.cut_values_.HostVector().begin(), cuts.cut_values_.HostVector().end());
  cuts.SetCategorical(true, max_cat);
  d_feature_types = dh::ToSpan(feature_types);
  auto quantiser = DummyRoundingFactor(&ctx);
  GPUHistEvaluator evaluator;
  auto shared_inputs = ResetEvaluator(&ctx, &evaluator, tparam, quantiser, cuts, d_feature_types,
                                      feature_set.size());

  {
    // -1.0s go right
    // -3.0s go left
    auto parent_sum = quantiser[0].ToFixedPoint(GradientPairPrecise{-5.0, 3.0});
    dh::device_vector<GradientPairInt64> d_parent_sum(1, parent_sum);
    auto feature_histogram = ConvertToInteger(&ctx, {{-1.0, 1.0}, {-1.0, 1.0}, {-3.0, 1.0}});
    EvaluateSplitInputs input{0, 0, dh::ToSpan(d_parent_sum), dh::ToSpan(feature_set),
                              dh::ToSpan(feature_histogram)};
    DeviceSplitCandidate result = evaluator.EvaluateSingleSplit(&ctx, input, shared_inputs).split;
    CopyToHost(&ctx, &evaluator, input.nidx, input.nidx);
    auto cats = std::bitset<32>(evaluator.GetHostNodeCats(input.nidx)[0]);
    EXPECT_EQ(result.dir, kLeftDir);
    EXPECT_EQ(cats, std::bitset<32>("11000000000000000000000000000000"));
    EXPECT_EQ(result.left_sum + result.right_sum, parent_sum);
  }

  {
    // -1.0s go right
    // -3.0s go left
    auto parent_sum = quantiser[0].ToFixedPoint(GradientPairPrecise{-7.0, 3.0});
    dh::device_vector<GradientPairInt64> d_parent_sum(1, parent_sum);
    auto feature_histogram = ConvertToInteger(&ctx, {{-1.0, 1.0}, {-3.0, 1.0}, {-3.0, 1.0}});
    EvaluateSplitInputs input{1, 0, dh::ToSpan(d_parent_sum), dh::ToSpan(feature_set),
                              dh::ToSpan(feature_histogram)};
    DeviceSplitCandidate result = evaluator.EvaluateSingleSplit(&ctx, input, shared_inputs).split;
    CopyToHost(&ctx, &evaluator, input.nidx, input.nidx);
    auto cats = std::bitset<32>(evaluator.GetHostNodeCats(input.nidx)[0]);
    EXPECT_EQ(result.dir, kLeftDir);
    EXPECT_EQ(cats, std::bitset<32>("10000000000000000000000000000000"));
    EXPECT_EQ(result.left_sum + result.right_sum, parent_sum);
  }
  {
    // All -1.0, gain from splitting should be 0.0
    auto parent_sum = quantiser[0].ToFixedPoint(GradientPairPrecise{-3.0, 3.0});
    dh::device_vector<GradientPairInt64> d_parent_sum(1, parent_sum);
    auto feature_histogram = ConvertToInteger(&ctx, {{-1.0, 1.0}, {-1.0, 1.0}, {-1.0, 1.0}});
    EvaluateSplitInputs input{2, 0, dh::ToSpan(d_parent_sum), dh::ToSpan(feature_set),
                              dh::ToSpan(feature_histogram)};
    DeviceSplitCandidate result = evaluator.EvaluateSingleSplit(&ctx, input, shared_inputs).split;
    EXPECT_EQ(result.dir, kLeftDir);
    EXPECT_FLOAT_EQ(result.loss_chg, 0.0f);
    EXPECT_EQ(result.left_sum + result.right_sum, parent_sum);
  }
  // With 3.0/3.0 missing values
  // Forward, first 2 categories are selected, while the last one go to left along with missing
  // value
  {
    auto parent_sum = quantiser[0].ToFixedPoint(GradientPairPrecise{0.0, 6.0});
    dh::device_vector<GradientPairInt64> d_parent_sum(1, parent_sum);
    auto feature_histogram = ConvertToInteger(&ctx, {{-1.0, 1.0}, {-1.0, 1.0}, {-1.0, 1.0}});
    EvaluateSplitInputs input{3, 0, dh::ToSpan(d_parent_sum), dh::ToSpan(feature_set),
                              dh::ToSpan(feature_histogram)};
    DeviceSplitCandidate result = evaluator.EvaluateSingleSplit(&ctx, input, shared_inputs).split;
    CopyToHost(&ctx, &evaluator, input.nidx, input.nidx);
    auto cats = std::bitset<32>(evaluator.GetHostNodeCats(input.nidx)[0]);
    EXPECT_EQ(cats, std::bitset<32>("11000000000000000000000000000000"));
    EXPECT_EQ(result.dir, kLeftDir);
    EXPECT_EQ(result.left_sum + result.right_sum, parent_sum);
  }
  {
    // -1.0s go right
    // -3.0s go left
    auto parent_sum = quantiser[0].ToFixedPoint(GradientPairPrecise{-5.0, 3.0});
    dh::device_vector<GradientPairInt64> d_parent_sum(1, parent_sum);
    auto feature_histogram = ConvertToInteger(&ctx, {{-1.0, 1.0}, {-3.0, 1.0}, {-1.0, 1.0}});
    EvaluateSplitInputs input{4, 0, dh::ToSpan(d_parent_sum), dh::ToSpan(feature_set),
                              dh::ToSpan(feature_histogram)};
    DeviceSplitCandidate result = evaluator.EvaluateSingleSplit(&ctx, input, shared_inputs).split;
    CopyToHost(&ctx, &evaluator, input.nidx, input.nidx);
    auto cats = std::bitset<32>(evaluator.GetHostNodeCats(input.nidx)[0]);
    EXPECT_EQ(result.dir, kLeftDir);
    EXPECT_EQ(cats, std::bitset<32>("10100000000000000000000000000000"));
    EXPECT_EQ(result.left_sum + result.right_sum, parent_sum);
  }
  {
    // -1.0s go right
    // -3.0s go left
    auto parent_sum = quantiser[0].ToFixedPoint(GradientPairPrecise{-5.0, 3.0});
    dh::device_vector<GradientPairInt64> d_parent_sum(1, parent_sum);
    auto feature_histogram = ConvertToInteger(&ctx, {{-3.0, 1.0}, {-1.0, 1.0}, {-3.0, 1.0}});
    EvaluateSplitInputs input{5, 0, dh::ToSpan(d_parent_sum), dh::ToSpan(feature_set),
                              dh::ToSpan(feature_histogram)};
    DeviceSplitCandidate result = evaluator.EvaluateSingleSplit(&ctx, input, shared_inputs).split;
    CopyToHost(&ctx, &evaluator, input.nidx, input.nidx);
    auto cats = std::bitset<32>(evaluator.GetHostNodeCats(input.nidx)[0]);
    EXPECT_EQ(cats, std::bitset<32>("01000000000000000000000000000000"));
    EXPECT_EQ(result.left_sum + result.right_sum, parent_sum);
  }
}

TEST(GpuHist, PartitionTwoFeatures) {
  auto ctx = MakeCUDACtx(0);
  TrainParam tparam = ZeroParam();
  tparam.max_cat_to_onehot = 0;

  common::HistogramCuts cuts{2};
  cuts.cut_values_.HostVector() = std::vector<float>{0.0, 1.0, 2.0, 0.0, 1.0, 2.0};
  cuts.cut_ptrs_.HostVector() = std::vector<uint32_t>{0, 3, 6};
  cuts.cut_ptrs_.SetDevice(ctx.Device());
  cuts.cut_values_.SetDevice(ctx.Device());
  thrust::device_vector<bst_feature_t> feature_set = std::vector<bst_feature_t>{0, 1};

  dh::device_vector<FeatureType> feature_types(feature_set.size(), FeatureType::kCategorical);
  common::Span<FeatureType> d_feature_types(dh::ToSpan(feature_types));
  auto max_cat =
      *std::max_element(cuts.cut_values_.HostVector().begin(), cuts.cut_values_.HostVector().end());
  cuts.SetCategorical(true, max_cat);

  auto quantiser = DummyRoundingFactor(&ctx);
  GPUHistEvaluator evaluator;
  auto shared_inputs = ResetEvaluator(&ctx, &evaluator, tparam, quantiser, cuts, d_feature_types,
                                      feature_set.size());

  {
    auto parent_sum = quantiser[0].ToFixedPoint(GradientPairPrecise{-6.0, 3.0});
    dh::device_vector<GradientPairInt64> d_parent_sum(1, parent_sum);
    auto feature_histogram = ConvertToInteger(
        &ctx, {{-2.0, 1.0}, {-2.0, 1.0}, {-2.0, 1.0}, {-1.0, 1.0}, {-1.0, 1.0}, {-4.0, 1.0}});
    EvaluateSplitInputs input{0, 0, dh::ToSpan(d_parent_sum), dh::ToSpan(feature_set),
                              dh::ToSpan(feature_histogram)};
    DeviceSplitCandidate result = evaluator.EvaluateSingleSplit(&ctx, input, shared_inputs).split;
    CopyToHost(&ctx, &evaluator, input.nidx, input.nidx);
    auto cats = std::bitset<32>(evaluator.GetHostNodeCats(input.nidx)[0]);
    EXPECT_EQ(result.findex, 1);
    EXPECT_EQ(cats, std::bitset<32>("11000000000000000000000000000000"));
    EXPECT_EQ(result.left_sum + result.right_sum, parent_sum);
  }

  {
    auto parent_sum = quantiser[0].ToFixedPoint(GradientPairPrecise{-6.0, 3.0});
    dh::device_vector<GradientPairInt64> d_parent_sum(1, parent_sum);
    auto feature_histogram = ConvertToInteger(
        &ctx, {{-2.0, 1.0}, {-2.0, 1.0}, {-2.0, 1.0}, {-1.0, 1.0}, {-2.5, 1.0}, {-2.5, 1.0}});
    EvaluateSplitInputs input{1, 0, dh::ToSpan(d_parent_sum), dh::ToSpan(feature_set),
                              dh::ToSpan(feature_histogram)};
    DeviceSplitCandidate result = evaluator.EvaluateSingleSplit(&ctx, input, shared_inputs).split;
    CopyToHost(&ctx, &evaluator, input.nidx, input.nidx);
    auto cats = std::bitset<32>(evaluator.GetHostNodeCats(input.nidx)[0]);
    EXPECT_EQ(result.findex, 1);
    EXPECT_EQ(cats, std::bitset<32>("10000000000000000000000000000000"));
    EXPECT_EQ(result.left_sum + result.right_sum, parent_sum);
  }
}

TEST(GpuHist, PartitionInterleavedFeatures) {
  auto ctx = MakeCUDACtx(0);
  TrainParam tparam = ZeroParam();
  tparam.max_cat_to_onehot = 3;

  common::HistogramCuts cuts{5};
  cuts.cut_values_.HostVector() =
      std::vector<float>{0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 0.0, 1.0, 0.0, 1.0, 2.0};
  // Features 0 and 4 are partition-based. Feature 1 is numerical, feature 2 is one-hot, and
  // feature 3 is empty.
  cuts.cut_ptrs_.HostVector() = std::vector<uint32_t>{0, 3, 6, 8, 8, 11};
  cuts.cut_ptrs_.SetDevice(ctx.Device());
  cuts.cut_values_.SetDevice(ctx.Device());
  thrust::device_vector<bst_feature_t> feature_set = std::vector<bst_feature_t>{0, 1, 2, 3, 4};
  dh::device_vector<FeatureType> feature_types{std::vector<FeatureType>{
      FeatureType::kCategorical, FeatureType::kNumerical, FeatureType::kCategorical,
      FeatureType::kCategorical, FeatureType::kCategorical}};
  auto max_cat =
      *std::max_element(cuts.cut_values_.HostVector().begin(), cuts.cut_values_.HostVector().end());
  cuts.SetCategorical(true, max_cat);

  auto quantiser = DummyRoundingFactor(&ctx);
  GPUHistEvaluator evaluator;
  auto shared_inputs = ResetEvaluator(&ctx, &evaluator, tparam, quantiser, cuts,
                                      dh::ToSpan(feature_types), feature_set.size());

  auto parent_sum = quantiser[0].ToFixedPoint(GradientPairPrecise{-6.0, 3.0});
  dh::device_vector<GradientPairInt64> d_parent_sum(1, parent_sum);

  auto best_split_feature_4 = ConvertToInteger(&ctx, {{-2.0, 1.0},
                                                      {-2.0, 1.0},
                                                      {-2.0, 1.0},
                                                      {-2.0, 1.0},
                                                      {-2.0, 1.0},
                                                      {-2.0, 1.0},
                                                      {-3.0, 1.0},
                                                      {-3.0, 2.0},
                                                      {-1.0, 1.0},
                                                      {-1.0, 1.0},
                                                      {-4.0, 1.0}});
  EvaluateSplitInputs input{0, 0, dh::ToSpan(d_parent_sum), dh::ToSpan(feature_set),
                            dh::ToSpan(best_split_feature_4)};
  auto result = evaluator.EvaluateSingleSplit(&ctx, input, shared_inputs).split;
  EXPECT_EQ(result.findex, 4);
  CopyToHost(&ctx, &evaluator, input.nidx, input.nidx);
  EXPECT_EQ(std::bitset<32>(evaluator.GetHostNodeCats(input.nidx)[0]),
            std::bitset<32>("11000000000000000000000000000000"));
  EXPECT_EQ(result.left_sum + result.right_sum, parent_sum);

  auto best_split_feature_0 = ConvertToInteger(&ctx, {{-1.0, 1.0},
                                                      {-1.0, 1.0},
                                                      {-4.0, 1.0},
                                                      {-2.0, 1.0},
                                                      {-2.0, 1.0},
                                                      {-2.0, 1.0},
                                                      {-3.0, 1.0},
                                                      {-3.0, 2.0},
                                                      {-2.0, 1.0},
                                                      {-2.0, 1.0},
                                                      {-2.0, 1.0}});
  thrust::device_vector<EvaluateSplitInputs> inputs(2);
  inputs[0] = EvaluateSplitInputs{1, 0, dh::ToSpan(d_parent_sum), dh::ToSpan(feature_set),
                                  dh::ToSpan(best_split_feature_4)};
  // Leave a gap in the node IDs covered by CopyToHost.
  inputs[1] = EvaluateSplitInputs{3, 0, dh::ToSpan(d_parent_sum), dh::ToSpan(feature_set),
                                  dh::ToSpan(best_split_feature_0)};
  thrust::device_vector<GPUExpandEntry> results(2);
  evaluator.EvaluateSplits(&ctx, dh::ToSpan(inputs), shared_inputs, 3, dh::ToSpan(results));
  CopyToHost(&ctx, &evaluator, 1, 3);

  thrust::host_vector<GPUExpandEntry> h_results = results;
  EXPECT_EQ(h_results[0].split.findex, 4);
  EXPECT_EQ(h_results[1].split.findex, 0);
  EXPECT_EQ(std::bitset<32>(evaluator.GetHostNodeCats(1)[0]),
            std::bitset<32>("11000000000000000000000000000000"));
  EXPECT_EQ(std::bitset<32>(evaluator.GetHostNodeCats(3)[0]),
            std::bitset<32>("11000000000000000000000000000000"));

  // Feature 0 is bins 0-2. Node 0 weights 4, 1, 1 sort as 1, 2, 0. Node 1 weights 1, 4, 1
  // sort as 0, 2, 1. Reading the other node's histogram fails that node. Feature 4 is bins
  // 8-10. Both nodes have weights 4, 1, 1 and sort as 9, 10, 8. Swapping a tie or skipping
  // the scatter leaves a different order.
  auto tied_node_0 = ConvertToInteger(&ctx, {{-4.0, 1.0},
                                             {-1.0, 1.0},
                                             {-1.0, 1.0},
                                             {-1.0, 1.0},
                                             {-1.0, 1.0},
                                             {-1.0, 1.0},
                                             {-1.0, 1.0},
                                             {-1.0, 1.0},
                                             {-4.0, 1.0},
                                             {-1.0, 1.0},
                                             {-1.0, 1.0}});
  auto tied_node_1 = ConvertToInteger(&ctx, {{-1.0, 1.0},
                                             {-4.0, 1.0},
                                             {-1.0, 1.0},
                                             {-1.0, 1.0},
                                             {-1.0, 1.0},
                                             {-1.0, 1.0},
                                             {-1.0, 1.0},
                                             {-1.0, 1.0},
                                             {-4.0, 1.0},
                                             {-1.0, 1.0},
                                             {-1.0, 1.0}});
  thrust::device_vector<EvaluateSplitInputs> tie_inputs(2);
  tie_inputs[0] = EvaluateSplitInputs{0, 0, dh::ToSpan(d_parent_sum), dh::ToSpan(feature_set),
                                      dh::ToSpan(tied_node_0)};
  tie_inputs[1] = EvaluateSplitInputs{1, 0, dh::ToSpan(d_parent_sum), dh::ToSpan(feature_set),
                                      dh::ToSpan(tied_node_1)};
  auto sorted = evaluator.SortHistogram(&ctx, dh::ToSpan(tie_inputs), shared_inputs);
  auto check_order = [&](std::size_t node, bst_feature_t fidx,
                         std::vector<bst_bin_t> const& expected) {
    auto offset = node * cuts.TotalBins() + cuts.Ptrs()[fidx];
    auto bins = sorted.subspan(offset, cuts.FeatureBins(fidx));
    std::vector<bst_bin_t> actual(bins.size());
    dh::CopyDeviceSpanToVector(&actual, bins);
    ctx.CUDACtx()->Stream().Sync();
    EXPECT_EQ(actual, expected);
  };
  check_order(0, 0, {1, 2, 0});
  check_order(1, 0, {0, 2, 1});
  check_order(0, 4, {9, 10, 8});
  check_order(1, 4, {9, 10, 8});

  // Reusing the evaluator with a one-hot threshold above every category count skips sorting.
  tparam.max_cat_to_onehot = 4;
  shared_inputs = ResetEvaluator(&ctx, &evaluator, tparam, quantiser, cuts,
                                 dh::ToSpan(feature_types), feature_set.size());
  EXPECT_TRUE(evaluator.SortHistogram(&ctx, dh::ToSpan(tie_inputs), shared_inputs).empty());
}

TEST(GpuHist, PartitionTwoNodes) {
  auto ctx = MakeCUDACtx(0);
  TrainParam tparam = ZeroParam();
  tparam.max_cat_to_onehot = 0;

  common::HistogramCuts cuts{1};
  cuts.cut_values_.HostVector() = std::vector<float>{0.0, 1.0, 2.0};
  cuts.cut_ptrs_.HostVector() = std::vector<uint32_t>{0, 3};
  cuts.cut_ptrs_.SetDevice(ctx.Device());
  cuts.cut_values_.SetDevice(ctx.Device());
  thrust::device_vector<bst_feature_t> feature_set = std::vector<bst_feature_t>{0};

  dh::device_vector<FeatureType> feature_types(feature_set.size(), FeatureType::kCategorical);
  common::Span<FeatureType> d_feature_types(dh::ToSpan(feature_types));
  auto max_cat =
      *std::max_element(cuts.cut_values_.HostVector().begin(), cuts.cut_values_.HostVector().end());
  cuts.SetCategorical(true, max_cat);

  auto quantiser = DummyRoundingFactor(&ctx);
  GPUHistEvaluator evaluator;
  auto shared_inputs = ResetEvaluator(&ctx, &evaluator, tparam, quantiser, cuts, d_feature_types,
                                      feature_set.size());

  {
    auto parent_sum = quantiser[0].ToFixedPoint(GradientPairPrecise{-6.0, 3.0});
    dh::device_vector<GradientPairInt64> d_parent_sum(1, parent_sum);
    auto feature_histogram_a = ConvertToInteger(
        &ctx, {{-1.0, 1.0}, {-2.5, 1.0}, {-2.5, 1.0}, {-1.0, 1.0}, {-1.0, 1.0}, {-4.0, 1.0}});
    thrust::device_vector<EvaluateSplitInputs> inputs(2);
    inputs[0] = EvaluateSplitInputs{0, 0, dh::ToSpan(d_parent_sum), dh::ToSpan(feature_set),
                                    dh::ToSpan(feature_histogram_a)};
    auto feature_histogram_b = ConvertToInteger(&ctx, {{-1.0, 1.0}, {-1.0, 1.0}, {-4.0, 1.0}});
    inputs[1] = EvaluateSplitInputs{1, 0, dh::ToSpan(d_parent_sum), dh::ToSpan(feature_set),
                                    dh::ToSpan(feature_histogram_b)};
    thrust::device_vector<GPUExpandEntry> results(2);
    evaluator.EvaluateSplits(&ctx, dh::ToSpan(inputs), shared_inputs, 1, dh::ToSpan(results));
    CopyToHost(&ctx, &evaluator, 0, 1);
    EXPECT_EQ(std::bitset<32>(evaluator.GetHostNodeCats(0)[0]),
              std::bitset<32>("10000000000000000000000000000000"));
    EXPECT_EQ(std::bitset<32>(evaluator.GetHostNodeCats(1)[0]),
              std::bitset<32>("11000000000000000000000000000000"));
  }
}

void TestEvaluateSingleSplit(bool is_categorical) {
  auto ctx = MakeCUDACtx(0);
  auto quantiser = DummyRoundingFactor(&ctx);
  auto parent_sum = quantiser[0].ToFixedPoint(GradientPairPrecise{0.0, 1.0});
  dh::device_vector<GradientPairInt64> d_parent_sum(1, parent_sum);
  TrainParam tparam = ZeroParam();

  common::HistogramCuts cuts{MakeCutsForTest({1.0, 2.0, 11.0, 12.0}, {0, 2, 4}, ctx.Device())};
  thrust::device_vector<bst_feature_t> feature_set = std::vector<bst_feature_t>{0, 1};

  // Setup gradients so that second feature gets higher gain
  auto feature_histogram =
      ConvertToInteger(&ctx, {{-0.5, 0.5}, {0.5, 0.5}, {-1.0, 0.5}, {1.0, 0.5}});

  dh::device_vector<FeatureType> feature_types(feature_set.size(), FeatureType::kCategorical);
  common::Span<FeatureType> d_feature_types;
  if (is_categorical) {
    auto max_cat = *std::max_element(cuts.cut_values_.HostVector().begin(),
                                     cuts.cut_values_.HostVector().end());
    cuts.SetCategorical(true, max_cat);
    d_feature_types = dh::ToSpan(feature_types);
  }

  EvaluateSplitInputs input{1, 0, dh::ToSpan(d_parent_sum), dh::ToSpan(feature_set),
                            dh::ToSpan(feature_histogram)};
  GPUHistEvaluator evaluator;
  auto shared_inputs = ResetEvaluator(&ctx, &evaluator, tparam, quantiser, cuts, d_feature_types,
                                      feature_set.size());

  DeviceSplitCandidate result = evaluator.EvaluateSingleSplit(&ctx, input, shared_inputs).split;

  EXPECT_EQ(result.findex, 1);
  if (is_categorical) {
    ASSERT_TRUE(std::isnan(result.fvalue));
  } else {
    EXPECT_EQ(result.fvalue, 11.0);
  }
  EXPECT_EQ(result.left_sum + result.right_sum, parent_sum);
}

TEST(GpuHist, EvaluateSingleSplit) { TestEvaluateSingleSplit(false); }

TEST(GpuHist, EvaluateSingleCategoricalSplit) { TestEvaluateSingleSplit(true); }

TEST(GpuHist, EvaluateSingleSplitMissing) {
  auto ctx = MakeCUDACtx(0);
  auto quantiser = DummyRoundingFactor(&ctx);
  auto parent_sum = quantiser[0].ToFixedPoint(GradientPairPrecise{1.0, 1.5});
  dh::device_vector<GradientPairInt64> d_parent_sum(1, parent_sum);
  TrainParam tparam = ZeroParam();

  thrust::device_vector<bst_feature_t> feature_set = std::vector<bst_feature_t>{0};
  auto cuts = MakeCutsForTest({1.0, 2.0}, {0, 2}, ctx.Device());
  auto feature_histogram = ConvertToInteger(&ctx, {{-0.5, 0.5}, {0.5, 0.5}});
  EvaluateSplitInputs input{1, 0, dh::ToSpan(d_parent_sum), dh::ToSpan(feature_set),
                            dh::ToSpan(feature_histogram)};
  GPUHistEvaluator evaluator;
  auto shared_inputs =
      ResetEvaluator(&ctx, &evaluator, tparam, quantiser, cuts, {}, feature_set.size());

  DeviceSplitCandidate result = evaluator.EvaluateSingleSplit(&ctx, input, shared_inputs).split;

  EXPECT_EQ(result.findex, 0);
  EXPECT_EQ(result.fvalue, 1.0);
  EXPECT_EQ(result.dir, kRightDir);
  EXPECT_EQ(result.left_sum, quantiser[0].ToFixedPoint(GradientPairPrecise(-0.5, 0.5)));
  EXPECT_EQ(result.right_sum, quantiser[0].ToFixedPoint(GradientPairPrecise(1.5, 1.0)));
}

TEST(GpuHist, EvaluateSingleSplitEmpty) {
  auto ctx = MakeCUDACtx(0);
  TrainParam tparam = ZeroParam();
  auto quantiser = DummyRoundingFactor(&ctx);
  dh::device_vector<GradientPairInt64> d_parent_sum(
      1, quantiser[0].ToFixedPoint(GradientPairPrecise{-4.0, 2.0}));
  auto cuts = MakeCutsForTest({}, {0, 0}, ctx.Device());
  GPUHistEvaluator evaluator;
  auto shared_inputs = ResetEvaluator(&ctx, &evaluator, tparam, quantiser, cuts, {}, 0);
  EvaluateSplitInputs input{0, 0, dh::ToSpan(d_parent_sum), {}, {}};
  auto entry = evaluator.EvaluateSingleSplit(&ctx, input, shared_inputs);
  CopyToHost(&ctx, &evaluator, 0, 0);
  EXPECT_FLOAT_EQ(evaluator.GetHostNodeWeights().Base(0)[0], 2.0f);
  EXPECT_EQ(entry.left_hess + entry.right_hess, 2.0);
  EXPECT_EQ(entry.split.findex, -1);
  EXPECT_LT(entry.split.loss_chg, 0.0f);
}

// Feature 0 has a better split, but the algorithm must select feature 1
TEST(GpuHist, EvaluateSingleSplitFeatureSampling) {
  auto ctx = MakeCUDACtx(0);
  auto quantiser = DummyRoundingFactor(&ctx);
  auto parent_sum = quantiser[0].ToFixedPoint(GradientPairPrecise{0.0, 1.0});
  dh::device_vector<GradientPairInt64> d_parent_sum(1, parent_sum);
  TrainParam tparam = ZeroParam();
  tparam.UpdateAllowUnknown(Args{});

  thrust::device_vector<bst_feature_t> feature_set = std::vector<bst_feature_t>{1};
  auto cuts = MakeCutsForTest({1.0, 2.0, 11.0, 12.0}, {0, 2, 4}, ctx.Device());
  auto feature_histogram =
      ConvertToInteger(&ctx, {{-10.0, 0.5}, {10.0, 0.5}, {-0.5, 0.5}, {0.5, 0.5}});
  EvaluateSplitInputs input{1, 0, dh::ToSpan(d_parent_sum), dh::ToSpan(feature_set),
                            dh::ToSpan(feature_histogram)};
  GPUHistEvaluator evaluator;
  auto shared_inputs =
      ResetEvaluator(&ctx, &evaluator, tparam, quantiser, cuts, {}, feature_set.size());

  DeviceSplitCandidate result = evaluator.EvaluateSingleSplit(&ctx, input, shared_inputs).split;

  EXPECT_EQ(result.findex, 1);
  EXPECT_EQ(result.fvalue, 11.0);
  EXPECT_EQ(result.left_sum, quantiser[0].ToFixedPoint(GradientPairPrecise(-0.5, 0.5)));
  EXPECT_EQ(result.right_sum, quantiser[0].ToFixedPoint(GradientPairPrecise(0.5, 0.5)));
}

// Features 0 and 1 have identical gain, the algorithm must select 0
TEST(GpuHist, EvaluateSingleSplitBreakTies) {
  auto ctx = MakeCUDACtx(0);
  auto quantiser = DummyRoundingFactor(&ctx);
  auto parent_sum = quantiser[0].ToFixedPoint(GradientPairPrecise{0.0, 1.0});
  dh::device_vector<GradientPairInt64> d_parent_sum(1, parent_sum);
  TrainParam tparam = ZeroParam();
  tparam.UpdateAllowUnknown(Args{});

  thrust::device_vector<bst_feature_t> feature_set = std::vector<bst_feature_t>{0, 1};
  auto cuts = MakeCutsForTest({1.0, 2.0, 11.0, 12.0}, {0, 2, 4}, ctx.Device());
  auto feature_histogram =
      ConvertToInteger(&ctx, {{-0.5, 0.5}, {0.5, 0.5}, {-0.5, 0.5}, {0.5, 0.5}});
  EvaluateSplitInputs input{1, 0, dh::ToSpan(d_parent_sum), dh::ToSpan(feature_set),
                            dh::ToSpan(feature_histogram)};
  GPUHistEvaluator evaluator;
  auto shared_inputs =
      ResetEvaluator(&ctx, &evaluator, tparam, quantiser, cuts, {}, feature_set.size());

  DeviceSplitCandidate result = evaluator.EvaluateSingleSplit(&ctx, input, shared_inputs).split;

  EXPECT_EQ(result.findex, 0);
  EXPECT_EQ(result.fvalue, 1.0);
}

// Without missing values, the dense path must find the same split, with missing values going
// right.
TEST(GpuHist, EvaluateSingleSplitDense) {
  auto ctx = MakeCUDACtx(0);
  auto quantiser = DummyRoundingFactor(&ctx);
  auto parent_sum = quantiser[0].ToFixedPoint(GradientPairPrecise{0.0, 1.5});
  dh::device_vector<GradientPairInt64> d_parent_sum(1, parent_sum);
  TrainParam tparam = ZeroParam();
  tparam.UpdateAllowUnknown(Args{});

  thrust::device_vector<bst_feature_t> feature_set = std::vector<bst_feature_t>{0, 1};
  auto cuts = MakeCutsForTest({1.0, 2.0, 3.0, 11.0, 12.0, 13.0}, {0, 3, 6}, ctx.Device());
  // The bins of every feature add up to the parent sum.
  auto feature_histogram = ConvertToInteger(
      &ctx, {{-1.0, 0.5}, {0.25, 0.5}, {0.75, 0.5}, {-0.25, 0.5}, {-0.5, 0.5}, {0.75, 0.5}});
  EvaluateSplitInputs input{1, 0, dh::ToSpan(d_parent_sum), dh::ToSpan(feature_set),
                            dh::ToSpan(feature_histogram)};

  auto evaluate = [&](bool is_dense) {
    GPUHistEvaluator evaluator;
    auto shared_inputs =
        ResetEvaluator(&ctx, &evaluator, tparam, quantiser, cuts, {}, feature_set.size());
    shared_inputs.is_dense = is_dense;
    auto entry = evaluator.EvaluateSingleSplit(&ctx, input, shared_inputs);
    CopyToHost(&ctx, &evaluator, input.nidx, input.nidx);
    auto weights = evaluator.GetHostNodeWeights();
    EXPECT_FLOAT_EQ(weights.Base(input.nidx)[0], 0.0f);
    EXPECT_FLOAT_EQ(weights.Left(input.nidx)[0], 2.0f);
    EXPECT_FLOAT_EQ(weights.Right(input.nidx)[0], -1.0f);
    return entry.split;
  };
  auto sparse = evaluate(false);
  auto dense = evaluate(true);

  EXPECT_EQ(dense.dir, kRightDir);
  EXPECT_EQ(dense.dir, sparse.dir);
  EXPECT_EQ(dense.findex, sparse.findex);
  EXPECT_EQ(dense.fvalue, sparse.fvalue);
  EXPECT_EQ(dense.loss_chg, sparse.loss_chg);
  EXPECT_EQ(dense.left_sum, sparse.left_sum);
  EXPECT_EQ(dense.right_sum, sparse.right_sum);
}

TEST(GpuHist, EvaluateSplits) {
  auto ctx = MakeCUDACtx(0);
  thrust::device_vector<GPUExpandEntry> out_splits(2);
  auto quantiser = DummyRoundingFactor(&ctx);
  auto parent_sum = quantiser[0].ToFixedPoint(GradientPairPrecise{0.0, 1.0});
  dh::device_vector<GradientPairInt64> d_parent_sum(1, parent_sum);
  TrainParam tparam = ZeroParam();
  tparam.UpdateAllowUnknown(Args{});

  thrust::device_vector<bst_feature_t> feature_set = std::vector<bst_feature_t>{0, 1};
  auto cuts = MakeCutsForTest({1.0, 2.0, 11.0, 12.0}, {0, 2, 4}, ctx.Device());
  auto feature_histogram_left =
      ConvertToInteger(&ctx, {{-0.5, 0.5}, {0.5, 0.5}, {-1.0, 0.5}, {1.0, 0.5}});
  auto feature_histogram_right =
      ConvertToInteger(&ctx, {{-1.0, 0.5}, {1.0, 0.5}, {-0.5, 0.5}, {0.5, 0.5}});
  EvaluateSplitInputs input_left{1, 0, dh::ToSpan(d_parent_sum), dh::ToSpan(feature_set),
                                 dh::ToSpan(feature_histogram_left)};
  EvaluateSplitInputs input_right{2, 0, dh::ToSpan(d_parent_sum), dh::ToSpan(feature_set),
                                  dh::ToSpan(feature_histogram_right)};
  GPUHistEvaluator evaluator;
  auto shared_inputs =
      ResetEvaluator(&ctx, &evaluator, tparam, quantiser, cuts, {}, feature_set.size());

  dh::device_vector<EvaluateSplitInputs> inputs =
      std::vector<EvaluateSplitInputs>{input_left, input_right};
  evaluator.EvaluateSplits(&ctx, dh::ToSpan(inputs), shared_inputs, 2, dh::ToSpan(out_splits));

  GPUExpandEntry result_left = out_splits[0];
  EXPECT_EQ(result_left.split.findex, 1);
  EXPECT_EQ(result_left.split.fvalue, 11.0);

  GPUExpandEntry result_right = out_splits[1];
  EXPECT_EQ(result_right.split.findex, 0);
  EXPECT_EQ(result_right.split.fvalue, 1.0);
}

TEST_F(TestPartitionBasedSplit, GpuHist) {
  auto ctx = MakeCUDACtx(0);
  dh::device_vector<FeatureType> ft{std::vector<FeatureType>{FeatureType::kCategorical}};

  cuts_.cut_ptrs_.SetDevice(ctx.Device());
  cuts_.cut_values_.SetDevice(ctx.Device());

  // Convert the sample histogram to fixed point
  auto quantiser = DummyRoundingFactor(&ctx);
  thrust::host_vector<GradientPairInt64> h_hist;
  for (auto e : hist_[0]) {
    h_hist.push_back(quantiser[0].ToFixedPoint(e));
  }
  dh::device_vector<GradientPairInt64> d_hist = h_hist;
  dh::device_vector<bst_feature_t> feature_set{std::vector<bst_feature_t>{0}};

  dh::device_vector<GradientPairInt64> d_parent_sum(1, quantiser[0].ToFixedPoint(total_gpair_));
  EvaluateSplitInputs input{0, 0, dh::ToSpan(d_parent_sum), dh::ToSpan(feature_set),
                            dh::ToSpan(d_hist)};
  GPUHistEvaluator evaluator;
  auto shared_inputs = ResetEvaluator(&ctx, &evaluator, param_, quantiser, cuts_, dh::ToSpan(ft),
                                      feature_set.size());
  auto split = evaluator.EvaluateSingleSplit(&ctx, input, shared_inputs).split;
  ASSERT_NEAR(split.loss_chg, best_score_, 1e-2);
}
}  // namespace xgboost::tree
