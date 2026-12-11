/**
 * Copyright 2020-2026, XGBoost contributors
 */
#include <gtest/gtest.h>

#include <algorithm>  // for any_of, max_element
#include <bitset>     // for bitset
#include <cmath>      // for isnan
#include <cstdint>    // for uint32_t
#include <string>     // for to_string
#include <utility>    // for move
#include <vector>     // for vector

#include "../../../../src/tree/driver.h"  // for IsValidExpandEntry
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

GradientQuantiser DummyRoundingFactor(Context const* ctx) {
  thrust::device_vector<GradientPair> gpair(1);
  gpair[0] = {1000.f, 1000.f};  // Tests should not exceed sum of 1000
  GradientQuantiserGroup group{ctx, linalg::MakeVec(ctx->Device(), dh::ToSpan(gpair))};
  return group[0];
}

// A node with per-target parent sums and a target-major histogram. A single-target node is
// replicated across all targets by the evaluator.
struct Node {
  bst_node_t nidx;
  bst_node_t parent{-1};
  std::vector<GradientPairPrecise> parent_sum;  // [n_targets]
  std::vector<GradientPairPrecise> histogram;   // [n_targets, n_bins]

  Node(bst_node_t nidx, GradientPairPrecise parent, std::vector<GradientPairPrecise> hist)
      : nidx{nidx}, parent_sum{parent}, histogram{std::move(hist)} {}
  Node(bst_node_t nidx, std::vector<GradientPairPrecise> parent,
       std::vector<GradientPairPrecise> hist)
      : nidx{nidx}, parent_sum{std::move(parent)}, histogram{std::move(hist)} {}
};

struct Result {
  GPUExpandEntry entry;
  std::vector<GradientPairInt64> left_sum;
  std::vector<GradientPairInt64> right_sum;
  std::vector<float> base_weight;
  std::vector<float> left_weight;
  std::vector<float> right_weight;
  std::bitset<32> cats;
};

// Evaluate splits from host inputs.
class EvalHelper {
  Context const* ctx_;
  bst_target_t n_targets_;
  dh::device_vector<GradientQuantiser> roundings_;
  dh::device_vector<std::uint32_t> cut_ptrs_;
  dh::device_vector<float> cut_values_;
  dh::device_vector<FeatureType> feature_types_;
  std::size_t cat_storage_size_{0};
  TrainParam param_;
  std::vector<dh::device_vector<GradientPairInt64>> storage_;
  dh::device_vector<bst_feature_t> feature_set_;
  dh::device_vector<EvaluateSplitInputs> inputs_;

 public:
  GradientQuantiser quantiser;
  GPUHistEvaluator evaluator;

  EvalHelper(Context const* ctx, TrainParam const& param,
             std::vector<std::uint32_t> const& cut_ptrs, std::vector<float> const& cut_values,
             std::vector<FeatureType> const& feature_types = {}, bst_target_t n_targets = 1)
      : ctx_{ctx},
        n_targets_{n_targets},
        cut_ptrs_{cut_ptrs},
        cut_values_{cut_values},
        feature_types_{feature_types},
        param_{param},
        quantiser{DummyRoundingFactor(ctx)} {
    roundings_ = std::vector<GradientQuantiser>(n_targets, quantiser);
    auto is_cat = [](FeatureType ft) {
      return ft == FeatureType::kCategorical;
    };
    if (std::any_of(feature_types.cbegin(), feature_types.cend(), is_cat)) {
      auto max_cat = *std::max_element(cut_values.cbegin(), cut_values.cend());
      cat_storage_size_ = common::CatBitField::ComputeStorageSize(common::AsCat(max_cat) + 1);
    }
    evaluator.Reset(ctx, dh::ToSpan(cut_ptrs_), cut_values_.size(), dh::ToSpan(feature_types_),
                    cat_storage_size_ != 0, param, n_targets);
  }
  EvalHelper(Context const* ctx, TrainParam const& param, common::HistogramCuts const& cuts,
             std::vector<FeatureType> const& feature_types)
      : EvalHelper{ctx, param, cuts.cut_ptrs_.ConstHostVector(), cuts.cut_values_.ConstHostVector(),
                   feature_types} {}

  // Quantize the sums of all targets. A single sum is replicated across all targets.
  [[nodiscard]] std::vector<GradientPairInt64> ToFixed(
      std::vector<GradientPairPrecise> const& sums) const {
    CHECK(sums.size() == 1 || sums.size() == n_targets_);
    std::vector<GradientPairInt64> out;
    for (bst_target_t t = 0; t < n_targets_; ++t) {
      out.push_back(quantiser.ToFixedPoint(GradientPair(sums[sums.size() == 1 ? 0 : t])));
    }
    return out;
  }
  [[nodiscard]] std::vector<GradientPairInt64> ToFixed(GradientPairPrecise const& g) const {
    return this->ToFixed(std::vector{g});
  }

  [[nodiscard]] EvaluateSplitSharedInputs Shared() {
    return {dh::ToSpan(roundings_),
            dh::ToSpan(cut_ptrs_),
            thrust::raw_pointer_cast(cut_values_.data()),
            dh::ToSpan(feature_types_),
            cat_storage_size_,
            static_cast<bst_bin_t>(cut_values_.size()),
            static_cast<bst_feature_t>(feature_set_.size()),
            EvalParam{param_}};
  }

  common::Span<EvaluateSplitInputs const> MakeInputs(std::vector<Node> const& nodes,
                                                     std::vector<bst_feature_t> const& fset) {
    feature_set_ = fset;
    storage_.clear();
    storage_.reserve(nodes.size());
    std::vector<EvaluateSplitInputs> h_inputs;
    for (auto const& node : nodes) {
      auto replicate = node.parent_sum.size() == 1 ? n_targets_ : 1;
      CHECK_EQ(node.parent_sum.size() * replicate, n_targets_);
      CHECK_EQ(node.histogram.size() * replicate, cut_values_.size() * n_targets_);
      auto h_data = this->ToFixed(node.parent_sum);
      for (bst_target_t t = 0; t < replicate; ++t) {
        for (auto const& g : node.histogram) {
          h_data.push_back(quantiser.ToFixedPoint(GradientPair(g)));
        }
      }
      auto d_data = dh::ToSpan(storage_.emplace_back(h_data));
      h_inputs.push_back({node.nidx, 0, node.parent, d_data.subspan(0, n_targets_),
                          dh::ToSpan(feature_set_), d_data.subspan(n_targets_)});
    }
    inputs_ = h_inputs;
    return dh::ToSpan(inputs_);
  }

  std::vector<Result> Evaluate(std::vector<Node> const& nodes,
                               std::vector<bst_feature_t> const& fset, bool is_dense = false) {
    auto first_child = evaluator.ReserveChildren(nodes.size());
    auto d_inputs = this->MakeInputs(nodes, fset);
    dh::device_vector<GPUExpandEntry> d_out(nodes.size());
    bst_node_t max_nidx = 0;
    for (auto const& node : nodes) {
      max_nidx = std::max(max_nidx, node.nidx);
    }
    auto shared = this->Shared();
    shared.is_dense = is_dense;
    evaluator.EvaluateSplits(ctx_, d_inputs, shared, max_nidx, first_child, dh::ToSpan(d_out));
    evaluator.CopyToHost(ctx_, 0, max_nidx);
    ctx_->CUDACtx()->Stream().Sync();
    std::vector<GPUExpandEntry> h_out(d_out.size());
    thrust::copy(d_out.cbegin(), d_out.cend(), h_out.begin());

    auto weights = evaluator.GetHostNodeWeights();
    auto to_vec = [](common::Span<float const> s) {
      return std::vector<float>(s.cbegin(), s.cend());
    };
    std::vector<Result> results(nodes.size());
    for (std::size_t i = 0; i < nodes.size(); ++i) {
      auto& r = results[i];
      r.entry = h_out[i];
      auto const& split = r.entry.split;
      auto nidx = nodes[i].nidx;
      r.base_weight = to_vec(weights.Base(nidx));
      if (split.bin < 0) {
        continue;
      }
      r.left_weight = to_vec(weights.Left(nidx));
      r.right_weight = to_vec(weights.Right(nidx));
      r.left_sum.resize(n_targets_);
      r.right_sum.resize(n_targets_);
      dh::CopyDeviceSpanToVector(&r.left_sum, evaluator.GetNodeSum(r.entry.left_work_id));
      dh::CopyDeviceSpanToVector(&r.right_sum, evaluator.GetNodeSum(r.entry.RightWorkId()));
      ctx_->CUDACtx()->Stream().Sync();
      if (split.IsCategorical()) {
        r.cats = std::bitset<32>(evaluator.GetHostCategories()[nidx][0]);
      }
    }
    return results;
  }

  Result EvaluateOne(Node const& node, std::vector<bst_feature_t> const& fset,
                     bool is_dense = false) {
    return this->Evaluate({node}, fset, is_dense).front();
  }
};

constexpr auto kCat = FeatureType::kCategorical;
}  // anonymous namespace

TEST_F(TestCategoricalSplitWithMissing, GPUHistEvaluator) {
  auto ctx = MakeCUDACtx(0);
  EvalHelper eval{&ctx, param_, cuts_, {kCat}};
  auto r = eval.EvaluateOne({1, parent_sum_, feature_histogram_}, {0});
  ASSERT_EQ(r.entry.split.bin, 1);
  this->CheckResult(r.entry.split.loss_chg, r.entry.findex, r.entry.fvalue,
                    r.entry.split.IsCategorical(), r.entry.split.dir == kLeftDir,
                    eval.quantiser.ToFloatingPoint(r.left_sum[0]),
                    eval.quantiser.ToFloatingPoint(r.right_sum[0]));
}

TEST(GpuHist, ReserveChildWorkIds) {
  auto ctx = MakeCUDACtx(0);
  auto param = ZeroParam();
  EvalHelper eval{&ctx, param, {0, 2}, {0, 1}};
  Node root{0, {0, 2}, {{-1, 1}, {1, 1}}};
  auto first = eval.EvaluateOne(root, {0}).entry;
  EXPECT_EQ(first.left_work_id, 1);
  EXPECT_EQ(first.RightWorkId(), 2);

  auto right = root, left = root;
  right.nidx = first.RightWorkId();
  left.nidx = first.left_work_id;
  right.parent = left.parent = root.nidx;
  auto batch = eval.Evaluate({right, left}, {0});
  EXPECT_EQ(batch[0].entry.work_id, 2);
  EXPECT_EQ(batch[0].entry.left_work_id, 3);
  EXPECT_EQ(batch[0].entry.RightWorkId(), 4);
  EXPECT_EQ(batch[1].entry.work_id, 1);
  EXPECT_EQ(batch[1].entry.left_work_id, 5);
  EXPECT_EQ(batch[1].entry.RightWorkId(), 6);

  auto shared = eval.Shared();
  eval.evaluator.Reset(&ctx, shared.feature_segments, shared.n_total_bins_per_target,
                       shared.feature_types, false, param, shared.Targets());
  EXPECT_EQ(eval.EvaluateOne(root, {0}).entry.left_work_id, 1);
}

TEST(GpuHist, PrepareChildrenWithoutTreeCommit) {
  auto ctx = MakeCUDACtx(0);
  auto param = ZeroParam();
  param.monotone_constraints = {1};
  EvalHelper eval{&ctx, param, {0, 2}, {0, 1}};
  auto root = eval.EvaluateOne({0, {0, 2}, {{2, 1}, {-2, 1}}}, {0});
  ASSERT_GT(root.entry.split.loss_chg, 0.0f);
  ASSERT_FLOAT_EQ(root.left_weight.front(), -2.0f);
  ASSERT_FLOAT_EQ(root.right_weight.front(), 2.0f);

  // Evaluate the other sibling while the left one waits. Neither split is committed.
  eval.EvaluateOne({root.entry.RightWorkId(), {-2, 1}, {{-1, 0.5}, {-1, 0.5}}}, {0});
  std::vector<GradientPairInt64> left(1);
  dh::CopyDeviceSpanToVector(&left, eval.evaluator.GetNodeSum(root.entry.left_work_id));
  ctx.CUDACtx()->Stream().Sync();
  EXPECT_EQ(left, eval.ToFixed({2, 1}));

  // An unconstrained weight of +2 is clipped by the root's midpoint.
  auto child = eval.EvaluateOne({root.entry.left_work_id, {-2, 1}, {{-1, 0.5}, {-1, 0.5}}}, {0});
  EXPECT_FLOAT_EQ(child.base_weight.front(), 0.0f);
}

TEST(GpuHist, EvaluateInteractionConstraints) {
  auto ctx = MakeCUDACtx(0);
  auto param = ZeroParam();
  param.interaction_constraints = "[[0], [1]]";
  EvalHelper eval{&ctx, param, {0, 2, 4}, {0, 1, 0, 1}};
  // Feature 1 has the higher gain, but only feature 0 is sampled at the root.
  Node root{0, {0, 2}, {{-1, 1}, {1, 1}, {-4, 1}, {4, 1}}};
  ASSERT_EQ(eval.EvaluateOne(root, {0}).entry.findex, 0);

  Node left = root, right = root;
  left.nidx = 1;
  right.nidx = 2;
  left.parent = right.parent = root.nidx;
  auto blocked = eval.Evaluate({left, right}, {1});
  ASSERT_EQ(blocked[0].entry.findex, -1);
  ASSERT_EQ(blocked[1].entry.findex, -1);
  auto children = eval.Evaluate({left, right}, {0, 1});
  ASSERT_EQ(children.size(), 2);
  EXPECT_EQ(children[0].entry.findex, 0);
  EXPECT_EQ(children[1].entry.findex, 0);
}

// Two winners in the same batch inherit different groups. Both masks must be
// available to the following batch, even when its only sampled feature is forbidden.
TEST(GpuHist, BatchedInteractionMasks) {
  auto ctx = MakeCUDACtx(0);
  auto param = ZeroParam();
  param.interaction_constraints = "[[0, 1], [0, 2]]";
  EvalHelper eval{&ctx, param, {0, 2, 4, 6}, {0, 1, 0, 1, 0, 1}};
  Node root{0, {0, 2}, {{-1, 1}, {1, 1}, {-4, 1}, {4, 1}, {-1, 1}, {1, 1}}};
  ASSERT_EQ(eval.EvaluateOne(root, {0}).entry.findex, 0);
  Node left = root, right = root;
  left.nidx = 1;
  right.nidx = 2;
  left.parent = right.parent = 0;
  std::swap(right.histogram[2], right.histogram[4]);
  std::swap(right.histogram[3], right.histogram[5]);
  auto children = eval.Evaluate({left, right}, {1, 2});
  ASSERT_EQ(children[0].entry.findex, 1);
  ASSERT_EQ(children[1].entry.findex, 2);

  left.parent = 1;
  left.nidx = 3;
  right.parent = 2;
  right.nidx = 5;
  auto grandchildren = eval.Evaluate({left, right}, {1});
  EXPECT_EQ(grandchildren[0].entry.findex, 1);
  EXPECT_EQ(grandchildren[1].entry.findex, -1);
}

TEST(GpuHist, PartitionBasic) {
  auto ctx = MakeCUDACtx(0);
  TrainParam tparam = ZeroParam();
  tparam.max_cat_to_onehot = 0;
  EvalHelper eval{&ctx, tparam, {0, 3}, {0.0, 1.0, 2.0}, {kCat}};
  auto check = [&](bst_node_t nidx, GradientPairPrecise parent,
                   std::vector<GradientPairPrecise> hist) {
    return eval.EvaluateOne({nidx, parent, hist}, {0});
  };
  {
    // All -1.0, gain from splitting should be 0.0
    auto r = check(0, {-3.0, 3.0}, {{-1.0, 1.0}, {-1.0, 1.0}, {-1.0, 1.0}});
    EXPECT_EQ(r.entry.split.dir, kLeftDir);
    EXPECT_FLOAT_EQ(r.entry.split.loss_chg, 0.0f);
  }
  {
    // With 3.0/3.0 missing values. Forward, first 2 categories are selected, while the last
    // one go to left along with missing value
    auto r = check(1, {0.0, 6.0}, {{-1.0, 1.0}, {-1.0, 1.0}, {-1.0, 1.0}});
    EXPECT_EQ(r.cats, std::bitset<32>("11000000000000000000000000000000"));
    EXPECT_EQ(r.entry.split.dir, kLeftDir);
  }
  {
    auto r = check(2, {-5.0, 3.0}, {{-1.0, 1.0}, {-3.0, 1.0}, {-1.0, 1.0}});
    EXPECT_EQ(r.entry.split.dir, kLeftDir);
    EXPECT_EQ(r.cats, std::bitset<32>("10100000000000000000000000000000"));
  }
  {
    auto r = check(3, {-5.0, 3.0}, {{-3.0, 1.0}, {-1.0, 1.0}, {-3.0, 1.0}});
    EXPECT_EQ(r.cats, std::bitset<32>("01000000000000000000000000000000"));
  }
}

TEST(GpuHist, PartitionInterleavedFeatures) {
  auto ctx = MakeCUDACtx(0);
  TrainParam tparam = ZeroParam();
  tparam.max_cat_to_onehot = 3;
  // Features 0 and 4 are partition-based. Feature 1 is numerical, feature 2 is one-hot, and
  // feature 3 is empty.
  EvalHelper eval{&ctx,
                  tparam,
                  {0, 3, 6, 8, 8, 11},
                  {0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 0.0, 1.0, 0.0, 1.0, 2.0},
                  {kCat, FeatureType::kNumerical, kCat, kCat, kCat}};
  std::vector<bst_feature_t> fset{0, 1, 2, 3, 4};
  GradientPairPrecise parent{-6.0, 3.0};

  std::vector<GradientPairPrecise> best_split_feature_4{
      {-2.0, 1.0}, {-2.0, 1.0}, {-2.0, 1.0}, {-2.0, 1.0}, {-2.0, 1.0}, {-2.0, 1.0},
      {-3.0, 1.0}, {-3.0, 2.0}, {0.0, 1.0},  {-3.0, 1.0}, {-3.0, 1.0}};
  std::vector<GradientPairPrecise> best_split_feature_0{
      {-1.0, 1.0}, {-1.0, 1.0}, {-4.0, 1.0}, {-2.0, 1.0}, {-2.0, 1.0}, {-2.0, 1.0},
      {-3.0, 1.0}, {-3.0, 2.0}, {-2.0, 1.0}, {-2.0, 1.0}, {-2.0, 1.0}};
  auto results =
      eval.Evaluate({{1, parent, best_split_feature_4}, {3, parent, best_split_feature_0}}, fset);
  EXPECT_EQ(results[0].entry.findex, 4);
  EXPECT_EQ(results[1].entry.findex, 0);
  EXPECT_EQ(results[0].cats, std::bitset<32>("10000000000000000000000000000000"));
  EXPECT_EQ(results[1].cats, std::bitset<32>("11000000000000000000000000000000"));

  // Feature 0 is bins 0-2. Node 0 weights 4, 1, 1 sort as 1, 2, 0. Node 1 weights 1, 4, 1
  // sort as 0, 2, 1. Reading the other node's histogram fails that node. Feature 4 is bins
  // 8-10. Both nodes have weights 4, 1, 1 and sort as 9, 10, 8. Swapping a tie or skipping
  // the scatter leaves a different order.
  std::vector<GradientPairPrecise> tied_node_0(11, {-1.0, 1.0}), tied_node_1(11, {-1.0, 1.0});
  tied_node_0[0] = tied_node_0[8] = {-4.0, 1.0};
  tied_node_1[1] = tied_node_1[8] = {-4.0, 1.0};
  auto d_inputs = eval.MakeInputs({{0, parent, tied_node_0}, {1, parent, tied_node_1}}, fset);
  auto shared = eval.Shared();
  auto sorted = eval.evaluator.SortHistogram(&ctx, d_inputs, shared);
  auto check_order = [&](std::size_t node, std::size_t first_bin,
                         std::vector<bst_bin_t> const& expected) {
    auto bins = sorted.subspan(node * shared.n_total_bins_per_target + first_bin, expected.size());
    std::vector<bst_bin_t> actual(bins.size());
    dh::CopyDeviceSpanToVector(&actual, bins);
    ctx.CUDACtx()->Stream().Sync();
    EXPECT_EQ(actual, expected);
  };
  check_order(0, 0, {1, 2, 0});
  check_order(1, 0, {0, 2, 1});
  check_order(0, 8, {9, 10, 8});
  check_order(1, 8, {9, 10, 8});

  // Reusing the evaluator with a one-hot threshold above every category count skips sorting.
  tparam.max_cat_to_onehot = 4;
  shared.param = EvalParam{tparam};
  eval.evaluator.Reset(&ctx, shared.feature_segments, shared.n_total_bins_per_target,
                       shared.feature_types, shared.cat_storage_size != 0, tparam,
                       shared.Targets());
  EXPECT_TRUE(eval.evaluator.SortHistogram(&ctx, d_inputs, shared).empty());
}

// Numerical and one-hot splits don't depend on the number of targets. Each single-target node
// is replicated across all targets, which must select the same split as a single target and
// scale the gain by the number of targets.
class GpuHistEvaluatorTargets : public ::testing::TestWithParam<bst_target_t> {
 protected:
  Context ctx_{MakeCUDACtx(0)};
  bst_target_t n_targets_{GetParam()};

  EvalHelper MakeEval(std::vector<std::uint32_t> const& cut_ptrs,
                      std::vector<float> const& cut_values,
                      std::vector<FeatureType> const& feature_types = {}) {
    return EvalHelper{&ctx_, ZeroParam(), cut_ptrs, cut_values, feature_types, n_targets_};
  }
  [[nodiscard]] std::vector<float> Replicate(float v) const {
    return std::vector<float>(n_targets_, v);
  }
};

TEST_P(GpuHistEvaluatorTargets, OneHotDense) {
  auto eval = this->MakeEval({0, 2, 4}, {1.0, 2.0, 11.0, 12.0}, {kCat, kCat});
  for (bool is_dense : {false, true}) {
    auto r = eval.EvaluateOne({1, {0.0, 1.0}, {{-0.5, 0.5}, {0.5, 0.5}, {-1.0, 0.5}, {1.0, 0.5}}},
                              {0, 1}, is_dense);

    EXPECT_EQ(r.entry.findex, 1);
    EXPECT_EQ(r.entry.split.bin, 2);  // Bin 2 holds category 11.
    EXPECT_EQ(r.cats, std::bitset<32>(0x80000000u >> 11));
    EXPECT_TRUE(std::isnan(r.entry.fvalue));
    EXPECT_EQ(r.entry.split.dir, kLeftDir);
  }
}

TEST_P(GpuHistEvaluatorTargets, EvaluateSingleSplitMissing) {
  auto eval = this->MakeEval({0, 2}, {1.0, 2.0});
  auto r = eval.EvaluateOne({1, {1.0, 1.5}, {{-0.5, 0.5}, {0.5, 0.5}}}, {0});

  EXPECT_EQ(r.entry.findex, 0);
  EXPECT_EQ(r.entry.fvalue, 1.0);
  EXPECT_EQ(r.entry.split.dir, kRightDir);
  EXPECT_EQ(r.left_sum, eval.ToFixed({-0.5, 0.5}));
  EXPECT_EQ(r.right_sum, eval.ToFixed({1.5, 1.0}));
}

TEST_P(GpuHistEvaluatorTargets, EvaluateSingleSplitEmpty) {
  auto eval = this->MakeEval({0, 0}, {});
  auto r = eval.EvaluateOne({0, {-4.0, 2.0}, {}}, {});
  EXPECT_EQ(r.base_weight, this->Replicate(2.0f));
  EXPECT_EQ(r.entry.left_hess + r.entry.right_hess, 2.0 * n_targets_);
  EXPECT_EQ(r.entry.findex, -1);
  EXPECT_LT(r.entry.split.loss_chg, 0.0f);
}

TEST_P(GpuHistEvaluatorTargets, OneHotMissingRight) {
  auto eval = this->MakeEval({0, 3}, {0.0, 1.0, 2.0}, {kCat});
  // The missing row and category 0 both have gradient +1.
  auto r = eval.EvaluateOne({0, {0, 4}, {{1, 1}, {-1, 1}, {-1, 1}}}, {0});
  EXPECT_EQ(r.entry.split.bin, 0);
  EXPECT_EQ(r.entry.split.dir, kRightDir);
  EXPECT_EQ(r.left_sum, eval.ToFixed({-2, 2}));
  EXPECT_EQ(r.right_sum, eval.ToFixed({2, 2}));
}

// Feature 0 has a better split, but the algorithm must select feature 1
TEST_P(GpuHistEvaluatorTargets, EvaluateSingleSplitFeatureSampling) {
  auto eval = this->MakeEval({0, 2, 4}, {1.0, 2.0, 11.0, 12.0});
  auto r = eval.EvaluateOne({1, {0.0, 1.0}, {{-10.0, 0.5}, {10.0, 0.5}, {-0.5, 0.5}, {0.5, 0.5}}},
                            /*fset=*/{1});

  EXPECT_EQ(r.entry.findex, 1);
  EXPECT_EQ(r.entry.split.bin, 2);
  EXPECT_EQ(r.entry.fvalue, 11.0);
  EXPECT_EQ(r.left_sum, eval.ToFixed({-0.5, 0.5}));
  EXPECT_EQ(r.right_sum, eval.ToFixed({0.5, 0.5}));
}

// Features 0 and 1 have identical gain, the algorithm must select 0
TEST_P(GpuHistEvaluatorTargets, EvaluateSingleSplitBreakTies) {
  auto eval = this->MakeEval({0, 2, 4}, {1.0, 2.0, 11.0, 12.0});
  auto r =
      eval.EvaluateOne({1, {0.0, 1.0}, {{-0.5, 0.5}, {0.5, 0.5}, {-0.5, 0.5}, {0.5, 0.5}}}, {0, 1});

  EXPECT_EQ(r.entry.findex, 0);
  EXPECT_EQ(r.entry.fvalue, 1.0);
}

// Without missing values, only the forward pass is run and missing values go right.
TEST_P(GpuHistEvaluatorTargets, EvaluateSingleSplitDense) {
  auto eval = this->MakeEval({0, 3, 6}, {1.0, 2.0, 3.0, 11.0, 12.0, 13.0});
  // The bins of every feature add up to the parent sum.
  for (bool is_dense : {false, true}) {
    auto r = eval.EvaluateOne(
        {1,
         {0.0, 1.5},
         {{-1.0, 0.5}, {0.25, 0.5}, {0.75, 0.5}, {-0.25, 0.5}, {-0.5, 0.5}, {0.75, 0.5}}},
        {0, 1}, is_dense);

    EXPECT_EQ(r.entry.split.dir, kRightDir);
    EXPECT_EQ(r.entry.findex, 0);
    EXPECT_EQ(r.entry.fvalue, 1.0);
    EXPECT_FLOAT_EQ(r.entry.split.loss_chg, 3.0f * n_targets_);
    EXPECT_EQ(r.left_sum, eval.ToFixed({-1.0, 0.5}));
    EXPECT_EQ(r.right_sum, eval.ToFixed({1.0, 1.0}));
    // weight = -G / H
    EXPECT_EQ(r.base_weight, this->Replicate(0.0f));
    EXPECT_EQ(r.left_weight, this->Replicate(2.0f));
    EXPECT_EQ(r.right_weight, this->Replicate(-1.0f));
  }
}

TEST_P(GpuHistEvaluatorTargets, EvaluateMultipleSplits) {
  auto eval = this->MakeEval({0, 2, 4}, {1.0, 2.0, 11.0, 12.0});
  GradientPairPrecise parent{0.0, 1.0};
  auto results = eval.Evaluate({{1, parent, {{-0.5, 0.5}, {0.5, 0.5}, {-1.0, 0.5}, {1.0, 0.5}}},
                                {2, parent, {{-1.0, 0.5}, {1.0, 0.5}, {-0.5, 0.5}, {0.5, 0.5}}}},
                               {0, 1});

  EXPECT_EQ(results[0].entry.findex, 1);
  EXPECT_EQ(results[0].entry.fvalue, 11.0);
  EXPECT_EQ(results[1].entry.findex, 0);
  EXPECT_EQ(results[1].entry.fvalue, 1.0);
}

INSTANTIATE_TEST_SUITE_P(GpuHist, GpuHistEvaluatorTargets, ::testing::Values(1, 3),
                         [](auto const& info) { return std::to_string(info.param); });

namespace {
TrainParam MultiTargetParam(Args args = {}) {
  TrainParam param;
  param.UpdateAllowUnknown(
      Args{{"min_child_weight", "0"}, {"reg_lambda", "0"}, {"learning_rate", "1"}});
  param.UpdateAllowUnknown(args);
  return param;
}
}  // anonymous namespace

TEST(GpuHist, MultiTargetDense) {
  auto ctx = MakeCUDACtx(0);
  constexpr bst_target_t kTargets = 2;
  // Target gradients are [4, 0, -4] and [0, -4, 4]. Only bin 2 separates the positive
  // and negative gradients for both targets when it is isolated.
  Node node{0, {{0, 4}, {0, 4}}, {{4, 1}, {0, 1}, {-4, 2}, {0, 1}, {-4, 1}, {4, 2}}};
  for (auto type : {FeatureType::kNumerical, kCat}) {
    EvalHelper eval{&ctx, MultiTargetParam(), {0, 3}, {0, 1, 2}, {type}, kTargets};
    auto r = eval.EvaluateOne(node, {0}, /*is_dense=*/true);
    if (type == kCat) {
      ASSERT_EQ(r.entry.split.kind, SplitKind::kOneHot);
      EXPECT_EQ(r.entry.split.dir, kLeftDir);
      EXPECT_EQ(r.entry.split.bin, 2);
      EXPECT_EQ(r.cats, std::bitset<32>(0x80000000u >> 2));
      EXPECT_TRUE(std::isnan(r.entry.fvalue));
    } else {
      ASSERT_EQ(r.entry.split.kind, SplitKind::kNumerical);
      EXPECT_EQ(r.entry.split.dir, kRightDir);
      EXPECT_EQ(r.entry.fvalue, 1);
    }
    EXPECT_EQ(r.left_sum, eval.ToFixed({{4, 2}, {-4, 2}}));
    EXPECT_EQ(r.right_sum, eval.ToFixed({{-4, 2}, {4, 2}}));
    // Weight = -G/H. The parent scores zero and each leaf scores G^2/H per target.
    EXPECT_EQ(r.base_weight, (std::vector<float>{0, 0}));
    EXPECT_EQ(r.left_weight, (std::vector<float>{-2, 2}));
    EXPECT_EQ(r.right_weight, (std::vector<float>{2, -2}));
    constexpr float leaf_score = 4.0f * 4.0f / 2.0f;
    EXPECT_EQ(r.entry.split.loss_chg, 2 * kTargets * leaf_score);
  }

  auto param = MultiTargetParam(Args{{"reg_alpha", "1"}, {"max_delta_step", "1"}});
  EvalHelper eval{&ctx, param, {0, 3}, {0, 1, 2}, {}, kTargets};
  auto r = eval.EvaluateOne(node, {0}, /*is_dense=*/true);
  // L1 shrinks |w| from 2 to 1.5, then the step limit clips it to 1. Each leaf scores
  // 2*|G| - H - 2*alpha per target at that weight.
  float clipped_leaf_score = 2 * 4 - 2 - 2 * param.reg_alpha;
  EXPECT_EQ(r.entry.split.loss_chg, 2 * kTargets * clipped_leaf_score);
}

TEST(GpuHist, MultiTargetPartition) {
  auto ctx = MakeCUDACtx(0);
  auto param = MultiTargetParam(Args{{"max_cat_to_onehot", "1"}});
  EvalHelper eval{&ctx, param, {0, 1, 5}, {0, 0, 1, 2, 3}, {FeatureType::kNumerical, kCat}, 2};

  // Each target has one row per category. Their gradients are [1, 0, 0, 1],
  // so the four observed rows sum to (2, 4).
  auto check = [&](GradientPairPrecise missing, DefaultDirection dir, GradientPairPrecise left,
                   GradientPairPrecise right, float expected_gain) {
    SCOPED_TRACE(::testing::Message() << "missing (gradient, Hessian) = " << missing);
    auto parent = GradientPairPrecise{2, 4} + missing;  // NOLINT
    auto r = eval.EvaluateOne({0, parent, {{0, 0}, {1, 1}, {0, 1}, {0, 1}, {1, 1}}}, {1});
    ASSERT_EQ(r.entry.split.kind, SplitKind::kPartition);
    ASSERT_EQ(r.entry.split.dir, dir);
    ASSERT_EQ(r.entry.findex, 1);
    ASSERT_TRUE(std::isnan(r.entry.fvalue));
    // Feature 1 starts at bin 1. The same two categories go right in both directions.
    ASSERT_EQ(r.entry.split.bin, dir == kLeftDir ? 2 : 3);
    ASSERT_EQ(r.cats, std::bitset<32>("01100000000000000000000000000000"));
    ASSERT_FLOAT_EQ(r.entry.split.loss_chg, expected_gain);
    ASSERT_EQ(r.left_sum, eval.ToFixed(left));
    ASSERT_EQ(r.right_sum, eval.ToFixed(right));
    ASSERT_EQ(r.entry.left_hess, 2 * left.GetHess());
    ASSERT_EQ(r.entry.right_hess, 2 * right.GetHess());
    ASSERT_EQ(r.base_weight, std::vector<float>(2, -parent.GetGrad() / parent.GetHess()));
    ASSERT_EQ(r.left_weight, (std::vector<float>{-1, -1}));
    ASSERT_EQ(r.right_weight, (std::vector<float>{0, 0}));
  };
  // With unit Hessians, gain per target is left_rows * right_rows / total_rows
  // because the child mean gradients differ by one.
  check({0, 0}, kLeftDir, {2, 2}, {0, 2}, 2.0f);   // No missing row; directions tie.
  check({1, 1}, kLeftDir, {3, 3}, {0, 2}, 2.4f);   // Missing row matches categories 0 and 3.
  check({0, 1}, kRightDir, {2, 2}, {0, 3}, 2.4f);  // Missing row matches categories 1 and 2.
}

TEST(GpuHist, RestorePartitionSumsAcrossWarps) {
  auto ctx = MakeCUDACtx(0);
  auto param = MultiTargetParam(Args{{"max_cat_to_onehot", "1"}});
  constexpr bst_target_t kTargets = 33;  // Warp 0 also restores target 32.
  EvalHelper eval{&ctx, param, {0, 4}, {0, 1, 2, 3}, {kCat}, kTargets};
  Node node{0, std::vector<GradientPairPrecise>{}, {}};
  std::vector<GradientPairPrecise> left;
  double expected_gain = 0;
  for (bst_target_t t = 0; t < kTargets; ++t) {
    // Two rows with a nonzero gradient go left. The other three, including missing, go right.
    float grad = t + 1;
    node.histogram.insert(node.histogram.end(), {{grad, 1}, {0, 1}, {0, 1}, {grad, 1}});
    node.parent_sum.emplace_back(2 * grad, 5);
    left.emplace_back(2 * grad, 2);
    expected_gain += (2.0 * 3.0 / 5.0) * grad * grad;
  }
  auto r = eval.EvaluateOne(node, {0});
  ASSERT_EQ(r.left_sum, eval.ToFixed(left));
  ASSERT_EQ(r.right_sum, eval.ToFixed({0, 3}));
  ASSERT_FLOAT_EQ(r.entry.split.loss_chg, expected_gain);
  ASSERT_EQ(r.left_weight.back(), -33.0f);
}

TEST(GpuHist, MultiTargetPartitionNoSplit) {
  auto ctx = MakeCUDACtx(0);
  auto param = MultiTargetParam(Args{{"max_cat_to_onehot", "1"}, {"max_cat_threshold", "1"}});
  EvalHelper eval{&ctx, param, {0, 2}, {0, 1}, {kCat}, 2};
  // No partition is allowed. Both targets keep their root weight (-gradient / Hessian).
  auto r = eval.EvaluateOne(
      {0, std::vector<GradientPairPrecise>{{2, 2}, {4, 2}}, {{0, 1}, {2, 1}, {1, 1}, {3, 1}}}, {0});
  ASSERT_EQ(r.entry.split.bin, -1);
  ASSERT_FALSE(IsValidExpandEntry(r.entry, param, 100));
  ASSERT_EQ(r.base_weight, (std::vector<float>{-1, -2}));
  ASSERT_EQ(r.entry.left_hess + r.entry.right_hess, 4);
}

TEST_F(TestPartitionBasedSplit, GpuHist) {
  auto ctx = MakeCUDACtx(0);
  EvalHelper eval{&ctx, param_, cuts_, {kCat}};
  auto node_hist = hist_[0];
  std::vector<GradientPairPrecise> hist(node_hist.cbegin(), node_hist.cend());
  auto r = eval.EvaluateOne({0, total_gpair_, hist}, {0});
  ASSERT_NEAR(r.entry.split.loss_chg, best_score_, 1e-2);
}
}  // namespace xgboost::tree
