/**
 * Copyright 2021-2026, XGBoost Contributors
 */
#include "../test_evaluate_splits.h"

#include <gtest/gtest.h>
#include <xgboost/base.h>        // for Args, GradientPairPrecise
#include <xgboost/context.h>     // for Context
#include <xgboost/data.h>        // for FeatureType, MetaInfo
#include <xgboost/tree_model.h>  // for RegTree

#include <algorithm>         // for copy
#include <cmath>             // for floor
#include <cstddef>           // for size_t
#include <cstdint>           // for int32_t, uint32_t
#include <initializer_list>  // for initializer_list
#include <memory>            // for make_shared, make_unique
#include <numeric>           // for accumulate, iota
#include <string>            // for to_string
#include <tuple>             // for make_tuple
#include <vector>            // for vector

#include "../../../../src/common/random.h"              // for ColumnSampler
#include "../../../../src/tree/hist/evaluate_splits.h"  // for HistEvaluator
#include "../../../../src/tree/hist/hist_param.h"       // for HistMakerTrainParam
#include "../../../../src/tree/tree_view.h"             // for ScalarTreeView
#include "../../helpers.h"  // for SimpleLCG, SimpleRealUniformDistribution

namespace xgboost::tree {
void TestPartitionBasedSplit::SetUp() {
  param_.UpdateAllowUnknown(
      Args{{"min_child_weight", "0"}, {"reg_lambda", "0"}, {"max_cat_to_onehot", "1"}});
  sorted_idx_.resize(n_bins_);
  std::iota(sorted_idx_.begin(), sorted_idx_.end(), 0);

  info_.num_col_ = 1;
  cuts_ = common::HistogramCuts{1};

  cuts_.SetCategorical(true, n_bins_);
  auto &h_cuts = cuts_.cut_ptrs_.HostVector();
  h_cuts[0] = 0;
  h_cuts[1] = n_bins_;
  auto &h_vals = cuts_.cut_values_.HostVector();
  h_vals.resize(n_bins_);
  std::iota(h_vals.begin(), h_vals.end(), 0.0);

  Context ctx;
  HistMakerTrainParam hist_param;
  hist_.Reset(cuts_.TotalBins(), hist_param.MaxCachedHistNodes(ctx.Device()));
  hist_.AllocateHistograms({0});
  auto node_hist = hist_[0];

  SimpleLCG lcg;
  SimpleRealUniformDistribution<double> grad_dist{-4.0, 4.0};
  SimpleRealUniformDistribution<double> hess_dist{0.0, 4.0};

  for (auto &e : node_hist) {
    e = GradientPairPrecise{grad_dist(&lcg), hess_dist(&lcg)};
    total_gpair_ += e;
  }

  auto enumerate = [this, n_feat = info_.num_col_](common::GHistRow hist,
                                                   GradientPairPrecise parent_sum) {
    int32_t best_thresh = -1;
    float best_score{-std::numeric_limits<float>::infinity()};
    TreeEvaluator evaluator{param_, static_cast<bst_feature_t>(n_feat), DeviceOrd::CPU(), 1u};
    auto tree_evaluator = evaluator.GetEvaluator();
    GradientPairPrecise left_sum;
    auto parent_gain = tree_evaluator.CalcGain(0, param_, GradStats{total_gpair_});
    for (size_t i = 0; i < hist.size() - 1; ++i) {
      left_sum += hist[i];
      auto right_sum = parent_sum - left_sum;
      auto gain =
          tree_evaluator.CalcSplitGain(param_, 0, 0, GradStats{left_sum}, GradStats{right_sum}) -
          parent_gain;
      if (gain > best_score) {
        best_score = gain;
        best_thresh = i;
      }
    }
    return std::make_tuple(best_thresh, best_score);
  };

  // enumerate all possible partitions to find the optimal split
  do {
    std::vector<GradientPairPrecise> sorted_hist(node_hist.size());
    for (size_t i = 0; i < sorted_hist.size(); ++i) {
      sorted_hist[i] = node_hist[sorted_idx_[i]];
    }
    auto [thresh, score] = enumerate({sorted_hist}, total_gpair_);
    if (score > best_score_) {
      best_score_ = score;
    }
  } while (std::next_permutation(sorted_idx_.begin(), sorted_idx_.end()));
}

TEST_F(TestPartitionBasedSplit, CPUHist) {
  Context ctx;
  // check the evaluator is returning the optimal split
  std::vector<FeatureType> ft{FeatureType::kCategorical};
  auto sampler = std::make_shared<common::ColumnSampler>();
  HistEvaluator evaluator{&ctx, &param_, info_, sampler};
  evaluator.InitRoot(GradStats{total_gpair_});
  std::vector<CPUExpandEntry> entries(1);
  evaluator.EvaluateSplits(hist_, cuts_, {ft}, &entries);
  ASSERT_FLOAT_EQ(entries[0].split.loss_chg, best_score_);
}

template <bst_target_t split_targets, bst_target_t targets = split_targets>
struct EvaluatorTestCase {
  static constexpr bst_target_t kSplitTargets = split_targets;
  static constexpr bst_target_t kTargets = targets;
};

template <typename TestCase>
class TestHistEvaluator : public ::testing::Test {
 protected:
  static constexpr auto kSplitTargets = TestCase::kSplitTargets;
  static constexpr auto kTargets = TestCase::kTargets;
  static constexpr bool kScalarTree = kTargets == 1;
  Context ctx_;
  TrainParam param_;
  common::HistogramCuts cuts_ = MakeCutsForTest({0.0, 1.0, 2.0}, {0, 3}, DeviceOrd::CPU());
  std::vector<FeatureType> ft_{FeatureType::kCategorical};
  std::unique_ptr<HistEvaluator> evaluator_;
  std::vector<CPUExpandEntry> entries_;
  linalg::Vector<float> weight_{{kSplitTargets}, DeviceOrd::CPU()};
  float root_hess_{0.0f};

  // A single histogram/missing sum is repeated across targets; otherwise use each target's data.
  // hist_data is target-major
  auto const &Evaluate(std::vector<std::vector<GradientPairPrecise>> const &hist_data,
                       std::vector<GradientPairPrecise> const &missing = {}, Args args = {}) {
    param_.UpdateAllowUnknown(Args{{"min_child_weight", "0"},
                                   {"reg_lambda", "0"},
                                   {"reg_alpha", "0"},
                                   {"max_delta_step", "0"},
                                   {"max_cat_to_onehot", "1"},
                                   {"max_cat_threshold", "64"}});
    param_.UpdateAllowUnknown(args);
    MetaInfo info;
    info.num_col_ = ft_.size();
    auto sampler = std::make_shared<common::ColumnSampler>();
    evaluator_ = std::make_unique<HistEvaluator>(&ctx_, info, &param_, kSplitTargets, sampler);
    std::vector<BoundedHistCollection> hist(kSplitTargets);
    std::vector<BoundedHistCollection const *> ptrs;
    linalg::Vector<GradientPairPrecise> parent({kSplitTargets}, ctx_.Device());
    root_hess_ = 0.0f;
    for (bst_target_t t = 0; t < kSplitTargets; ++t) {
      auto const &bins = hist_data.at(hist_data.size() == 1 ? 0 : t);
      CHECK_EQ(bins.size(), cuts_.TotalBins());
      hist[t].Reset(cuts_.TotalBins(), 2);
      hist[t].AllocateHistograms({0});
      std::copy(bins.begin(), bins.end(), hist[t][0].begin());
      ptrs.push_back(&hist[t]);
      auto sum = missing.empty() ? GradientPairPrecise{} : missing.at(missing.size() == 1 ? 0 : t);
      parent(t) = std::accumulate(bins.begin(), bins.begin() + cuts_.Ptrs()[1], sum);
      root_hess_ += parent(t).GetHess();
    }
    entries_.assign(1, CPUExpandEntry{0, 0});
    weight_ = evaluator_->InitRoot(parent.HostView());
    for (bst_target_t t = 0; t < kSplitTargets; ++t) {
      EXPECT_FLOAT_EQ(weight_(t), CalcWeight(param_, parent(t)));
    }
    evaluator_->EvaluateSplits(ptrs, cuts_, ft_, &entries_);
    EXPECT_EQ(sampler->GetFeatureSet(&ctx_, 0)->Size(), ft_.size());
    return entries_.front().split;
  }

  void CheckCategories(std::initializer_list<bool> expected) {
    auto const &split = entries_.front().split;
    ASSERT_TRUE(split.is_cat);
    common::KCatBitField bits{split.cat_bits};
    bst_cat_t cat = 0;
    for (bool selected : expected) {
      EXPECT_EQ(bits.Check(cat++), selected);
    }
  }

  void CheckApply() {
    RegTree tree{kTargets, static_cast<bst_feature_t>(ft_.size())};
    if constexpr (kScalarTree) {
      tree.SetRoot(weight_(0), root_hess_);
    } else {
      tree.SetRoot(weight_.HostView(), root_hess_);
    }
    evaluator_->ApplyTreeSplit(entries_.front(), &tree);
    EXPECT_EQ(tree.NumTargets(), kTargets);
    if constexpr (!kScalarTree) {
      EXPECT_EQ(tree.GetMultiTargetTree()->NumSplitTargets(), kSplitTargets);
    }
    // Projected leaves are finalized by the updater using full gradients.
    if constexpr (kSplitTargets == kTargets) {
      tree.FinalizeLeaves(param_.learning_rate);
    }
    auto view = [&] {
      if constexpr (kScalarTree) {
        return ScalarTreeView{&tree};
      } else {
        return tree.HostMtView();
      }
    }();
    // Check that the resulting tree is consistent with the generated split entry.
    auto const &split = entries_.front().split;
    ASSERT_EQ(view.Size(), 3);
    EXPECT_EQ(view.SplitIndex(0), split.SplitIndex());
    EXPECT_EQ(view.DefaultLeft(0), split.DefaultLeft());
    EXPECT_EQ(view.SplitType(0),
              split.is_cat ? FeatureType::kCategorical : FeatureType::kNumerical);
    EXPECT_EQ(view.NodeCats(0).size(), split.cat_bits.size());
    for (auto child : {view.LeftChild(0), view.RightChild(0)}) {
      auto const &sum = child == view.LeftChild(0) ? split.left_sum : split.right_sum;
      double hess = 0.0;
      for (bst_target_t t = 0; t < kSplitTargets; ++t) {
        auto stats = sum.at(t);
        hess += stats.GetHess();
        if constexpr (kSplitTargets == kTargets) {
          auto weight = [&] {
            if constexpr (kScalarTree) {
              return view.LeafValue(child);
            } else {
              return view.LeafValue(child)(t);
            }
          }();
          EXPECT_NEAR(weight, CalcWeight(param_, stats) * param_.learning_rate, kRtEps);
        }
      }
      EXPECT_FLOAT_EQ(view.SumHess(child), hess);
    }
  }
};

using HistEvaluatorCases =
    ::testing::Types<EvaluatorTestCase<1>,
                     EvaluatorTestCase<1, 2>,  // one projected gradient, two outputs
                     EvaluatorTestCase<2>>;
TYPED_TEST_SUITE(TestHistEvaluator, HistEvaluatorCases);

TYPED_TEST(TestHistEvaluator, Numeric) {
  for (auto threads : {1, 4}) {
    this->ctx_.nthread = threads;
    this->ft_ = {FeatureType::kNumerical, FeatureType::kNumerical};
    this->cuts_ = MakeCutsForTest({0.5, 1.0, 2.0, 3.0}, {0, 2, 4}, DeviceOrd::CPU());
    auto const &split = this->Evaluate({{{-0.5, 0.5}, {2.0, 0.5}, {0.5, 0.5}, {1.0, 0.5}}});
    EXPECT_FLOAT_EQ(split.loss_chg, 6.25f * this->kSplitTargets);
    EXPECT_EQ(split.SplitIndex(), 0);
    EXPECT_EQ(split.split_value, 0.5f);
    this->CheckApply();

    this->ft_.resize(1);
    this->cuts_ = MakeCutsForTest({0.0, 1.0, 2.0}, {0, 3}, DeviceOrd::CPU());
    for (auto missing : {-3.0, 3.0}) {
      auto const &split = this->Evaluate({{{-2.0, 1.0}, {0.0, 1.0}, {2.0, 1.0}}}, {{missing, 1.0}});
      EXPECT_FLOAT_EQ(split.loss_chg, 12.25f * this->kSplitTargets);
      EXPECT_EQ(split.DefaultLeft(), missing < 0.0);
      EXPECT_FALSE(split.is_cat);
      EXPECT_EQ(split.split_value, missing < 0.0 ? 0.0f : 1.0f);
      for (bst_target_t t = 0; t < this->kSplitTargets; ++t) {
        EXPECT_EQ(split.left_sum.at(t), GradientPairPrecise(missing < 0.0 ? -5.0 : -2.0, 2.0));
        EXPECT_EQ(split.right_sum.at(t), GradientPairPrecise(missing < 0.0 ? 2.0 : 5.0, 2.0));
      }
    }
  }
}

TYPED_TEST(TestHistEvaluator, NumericEmptyBins) {
  this->ft_ = {FeatureType::kNumerical};
  this->cuts_ = MakeCutsForTest({0.0, 1.0, 2.0, 3.0, 4.0}, {0, 5}, DeviceOrd::CPU());
  for (auto missing : {-3.0, 3.0}) {
    auto const &split = this->Evaluate(
        {{{0.0, 0.0}, {-2.0, 1.0}, {0.0, 0.0}, {2.0, 1.0}, {0.0, 0.0}}}, {{missing, 1.0}});
    EXPECT_FLOAT_EQ(split.loss_chg, 13.5f * this->kSplitTargets);
    EXPECT_EQ(split.DefaultLeft(), missing < 0.0);
    EXPECT_EQ(split.split_value, missing < 0.0 ? 2.0f : 1.0f);
    this->CheckApply();
  }

  // Leading and trailing empty bins must not move a split isolating missing values.
  this->cuts_ = MakeCutsForTest({0.0, 1.0, 2.0, 3.0}, {0, 4}, DeviceOrd::CPU());
  for (bool leading_empty : {true, false}) {
    std::vector<GradientPairPrecise> bins{{0.0, 0.0}, {-1.0, 1.0}, {0.0, 0.0}, {-1.0, 1.0}};
    if (!leading_empty) {
      std::reverse(bins.begin(), bins.end());
    }
    auto const &split = this->Evaluate({bins}, {{4.0, 1.0}});
    EXPECT_NEAR(split.loss_chg, (50.0f / 3.0f) * this->kSplitTargets, kRtEps);
    EXPECT_FALSE(split.DefaultLeft());
    EXPECT_EQ(split.split_value, leading_empty ? 3.0f : 2.0f);
    this->CheckApply();
  }
}

TYPED_TEST(TestHistEvaluator, OneHot) {
  for (auto missing : {-3.0, 3.0}) {
    auto const &split = this->Evaluate({{{1.0, 1.0}, {-2.0, 1.0}, {1.0, 1.0}}}, {{missing, 1.0}},
                                       {{"max_cat_to_onehot", "4"}});
    // Isolate category 1, grouping the missing gradient with the same sign.
    EXPECT_FLOAT_EQ(split.loss_chg, (missing < 0.0 ? 12.25f : 10.083333f) * this->kSplitTargets);
    EXPECT_EQ(split.DefaultLeft(), missing > 0.0);
    this->CheckCategories({false, true, false});
  }
  auto const &split = this->Evaluate(
      {{{1.0, 0.5}, {-0.5, 0.5}, {0.5, 0.5}}, {{0.5, 0.5}, {1.0, 0.5}, {-0.5, 0.5}}}, {},
      {{"max_cat_to_onehot", "4"},
       {"reg_alpha", "0.1"},
       {"reg_lambda", "1"},
       {"max_delta_step", "0.25"}});
  EXPECT_NEAR(split.loss_chg, this->kSplitTargets == 1 ? 0.3875f : 0.45f, kRtEps);
  EXPECT_EQ(split.split_value, 1.0f);
  this->CheckCategories({false, true, false});
  this->CheckApply();

  // For two categories, one-hot and partition scans find the same split gain.
  this->cuts_ = MakeCutsForTest({0.0, 1.0}, {0, 2}, DeviceOrd::CPU());
  auto onehot = this->Evaluate({{{2.0, 1.0}, {1.0, 1.0}}}, {}, {{"max_cat_to_onehot", "4"}});
  auto const &partition = this->Evaluate({{{2.0, 1.0}, {1.0, 1.0}}});
  EXPECT_EQ(onehot.loss_chg, partition.loss_chg);
}

TYPED_TEST(TestHistEvaluator, PartitionMissing) {
  this->cuts_ = MakeCutsForTest({0.0, 1.0, 2.0, 3.0}, {0, 4}, DeviceOrd::CPU());
  auto const &split =
      this->Evaluate({{{0.5, 0.5}, {0.5, 0.5}, {1.0, 1.0}, {1.0, 1.0}}}, {{-2.0, 3.0}});
  EXPECT_NEAR(split.loss_chg, 2.97619f * this->kSplitTargets, kRtEps * this->kSplitTargets);
  EXPECT_FALSE(split.DefaultLeft());
  EXPECT_TRUE(std::isnan(split.split_value));
  this->CheckCategories({true, false, false, false});
  for (bst_target_t t = 0; t < this->kSplitTargets; ++t) {
    EXPECT_EQ(split.left_sum.at(t), GradientPairPrecise(2.5, 2.5));
    EXPECT_EQ(split.right_sum.at(t), GradientPairPrecise(-1.5, 3.5));
  }
  this->CheckApply();

  // Only the second target benefits from this partition, with missing values on the right.
  this->cuts_ = MakeCutsForTest({0.0, 1.0, 2.0}, {0, 3}, DeviceOrd::CPU());
  auto const &mixed = this->Evaluate(
      {{{-3.0, 1.0}, {-3.0, 1.0}, {-3.0, 1.0}}, {{-3.0, 1.0}, {-3.0, 1.0}, {-2.0, 1.0}}},
      {{-3.0, 1.0}, {-2.0, 1.0}});
  EXPECT_FLOAT_EQ(mixed.loss_chg, this->kSplitTargets - 1);
  if constexpr (TestFixture::kSplitTargets > 1) {
    EXPECT_FALSE(mixed.DefaultLeft());
    this->CheckCategories({false, false, true});
    EXPECT_EQ(mixed.right_sum.at(0), GradientPairPrecise(-6.0, 2.0));
    EXPECT_EQ(mixed.right_sum.at(1), GradientPairPrecise(-4.0, 2.0));
    this->CheckApply();
  }
}

TYPED_TEST(TestHistEvaluator, PartitionParentWeight) {
  // Shift all category gradients to give the parent a positive, zero, or negative weight.
  for (auto offset : {-2.0, 0.0, 2.0}) {
    auto const &split =
        this->Evaluate({{{1.0 + offset, 1.0}, {-2.0 + offset, 1.0}, {1.0 + offset, 1.0}}});
    if (offset == 0.0 && this->kSplitTargets > 1) {
      // With multiple targets the zero projection still preserves bin order.
      EXPECT_FLOAT_EQ(split.loss_chg, 1.5f * this->kSplitTargets);
      this->CheckCategories({true, false, false});
    } else {
      // Isolate category 1; the child orientation can differ.
      EXPECT_FLOAT_EQ(split.loss_chg, 6.0f * this->kSplitTargets);
      common::KCatBitField bits{split.cat_bits};
      EXPECT_EQ(bits.Check(0), bits.Check(2));
      EXPECT_NE(bits.Check(0), bits.Check(1));
    }
  }
}

TYPED_TEST(TestHistEvaluator, PartitionUnregularizedOrder) {
  // -G/H sorts the categories as (1, 2, 0). Sorting by -G/(H + lambda) gives (2, 1, 0) and
  // misses isolating category 1: 2^2/(3+2) + 5^2/(2+2) - 7^2/(5+2) = 0.05.
  auto const &split =
      this->Evaluate({{{-4.0, 1.0}, {-2.0, 3.0}, {-1.0, 1.0}}}, {}, {{"reg_lambda", "2"}});
  EXPECT_NEAR(split.loss_chg, 0.05f * this->kSplitTargets, kRtEps);
  this->CheckCategories({false, true, false});
}

namespace {
using SplitEntryVec = SplitEntryContainer<std::vector<GradientPairPrecise>>;

// The scan of HistEvaluator before the scalar single-target scan: the vector split gain and an
// entry update for every bin, skipping empty bins after the first.
template <bst_bin_t d_step>
bool ReferenceScan(TrainParam const &param,
                   TreeEvaluator::SplitEvaluator<TrainParam> const &evaluator,
                   common::HistogramCuts const &cuts, bst_node_t nidx, bst_feature_t fidx,
                   common::Span<GradientPairPrecise const> hist, GradientPairPrecise parent_sum,
                   double parent_gain, SplitEntryVec *best) {
  auto const &ptrs = cuts.Ptrs();
  auto const &vals = cuts.Values();
  auto ibegin = static_cast<bst_bin_t>(d_step > 0 ? ptrs[fidx] : ptrs[fidx + 1] - 1);
  auto iend = static_cast<bst_bin_t>(d_step > 0 ? ptrs[fidx + 1] : ptrs[fidx] - 1);
  GradientPairPrecise left_sum, right_sum;
  auto left = linalg::MakeVec(&left_sum, 1);
  auto right = linalg::MakeVec(&right_sum, 1);
  for (bst_bin_t i = ibegin; i != iend; i += d_step) {
    if (i != ibegin && hist[i].GetGrad() == 0.0 && hist[i].GetHess() == 0.0) {
      continue;
    }
    left_sum += hist[i];
    right_sum = parent_sum - left_sum;
    if (d_step > 0) {
      auto loss_chg = evaluator.CalcSplitGain(param, nidx, fidx, left, right) - parent_gain;
      best->Update(loss_chg, fidx, vals[i], false, false, left, right);
    } else {
      auto split_pt = common::HistogramCuts::NumericBinLowerBound(ptrs, vals, fidx, i);
      auto loss_chg = evaluator.CalcSplitGain(param, nidx, fidx, right, left) - parent_gain;
      best->Update(loss_chg, fidx, split_pt, true, false, right, left);
    }
  }
  if (!best->is_cat) {
    best->cat_bits.clear();
  }
  return d_step > 0 && !(left_sum == parent_sum);
}

// The best numeric split of a node with the reference scan, starting from `best`.
SplitEntryVec ReferenceSplit(TrainParam const &param,
                             TreeEvaluator::SplitEvaluator<TrainParam> const &evaluator,
                             common::HistogramCuts const &cuts, bst_node_t nidx,
                             common::Span<GradientPairPrecise const> hist,
                             GradientPairPrecise parent_sum, SplitEntryVec best) {
  auto parent_gain = evaluator.CalcGain(nidx, param, linalg::MakeVec(&parent_sum, 1));
  for (bst_feature_t f = 0; f + 1 < cuts.Ptrs().size(); ++f) {
    if (ReferenceScan<+1>(param, evaluator, cuts, nidx, f, hist, parent_sum, parent_gain, &best)) {
      ReferenceScan<-1>(param, evaluator, cuts, nidx, f, hist, parent_sum, parent_gain, &best);
    }
  }
  best.loss_chg = ThresholdLossChange(best.loss_chg, parent_gain);
  return best;
}

void CheckSplit(SplitEntryVec const &split, SplitEntryVec const &expected, std::size_t node_idx) {
  EXPECT_EQ(split.loss_chg, expected.loss_chg) << "node: " << node_idx;
  EXPECT_EQ(split.sindex, expected.sindex) << "node: " << node_idx;
  EXPECT_EQ(split.split_value, expected.split_value) << "node: " << node_idx;
  EXPECT_EQ(split.is_cat, expected.is_cat) << "node: " << node_idx;
  EXPECT_EQ(split.cat_bits, expected.cat_bits) << "node: " << node_idx;
  EXPECT_EQ(split.left_sum, expected.left_sum) << "node: " << node_idx;
  EXPECT_EQ(split.right_sum, expected.right_sum) << "node: " << node_idx;
}

struct NodeHist {
  std::vector<GradientPairPrecise> hist;  // all features
  GradientPairPrecise parent_sum;
};
}  // namespace

// The single-target scan must choose the same split as the per-bin reference scan.
TEST(HistEvaluator, SingleTargetScan) {
  bst_feature_t constexpr kCols = 4;
  bst_bin_t constexpr kBins = 6;
  std::vector<float> values;
  std::vector<std::uint32_t> ptrs{0};
  for (bst_feature_t f = 0; f < kCols; ++f) {
    for (bst_bin_t b = 0; b < kBins; ++b) {
      values.push_back(static_cast<float>(b));
    }
    ptrs.push_back(ptrs.back() + kBins);
  }
  auto cuts = MakeCutsForTest(values, ptrs, DeviceOrd::CPU());
  std::vector<FeatureType> ft(kCols, FeatureType::kNumerical);
  MetaInfo info;
  info.num_col_ = kCols;

  std::vector<Args> configs{
      {{"reg_lambda", "1"}, {"min_child_weight", "0"}},
      {{"reg_lambda", "0"}, {"min_child_weight", "0"}},
      // Splits near either end leave a child under the minimum weight.
      {{"reg_lambda", "1"}, {"min_child_weight", "4"}},
      {{"reg_alpha", "0.5"}, {"max_delta_step", "0.7"}, {"min_child_weight", "1"}},
      {{"monotone_constraints", "(1,-1,0,1)"}, {"min_child_weight", "0"}},
      {{"monotone_constraints", "(-1,1,1,0)"}, {"reg_lambda", "0"}, {"min_child_weight", "1"}},
  };

  std::vector<NodeHist> nodes;
  // The same bins for every feature, which gives equal gains across features.
  auto repeat = [&](std::vector<GradientPairPrecise> const &bins, GradientPairPrecise missing) {
    CHECK_EQ(bins.size(), kBins);
    NodeHist node;
    for (bst_feature_t f = 0; f < kCols; ++f) {
      node.hist.insert(node.hist.end(), bins.cbegin(), bins.cend());
    }
    node.parent_sum = std::accumulate(bins.cbegin(), bins.cend(), missing);
    nodes.push_back(node);
  };
  // Mirrored bins tie within a feature in the forward scan: (1, 1) | (-3, 3) and (-3, 3) | (1, 1).
  repeat({{1.0, 1.0}, {-2.0, 1.0}, {0.0, 0.0}, {-2.0, 1.0}, {1.0, 1.0}, {0.0, 0.0}}, {});
  // With lambda = 1, the best gain ties within a feature in the backward scan:
  // (-9, 6) | (-1, 2) and (-5, 2) | (-5, 6).
  repeat({{-3.0, 1.0}, {-2.0, 2.0}, {-2.0, 2.0}, {-1.0, 2.0}, {0.0, 0.0}, {0.0, 0.0}}, {-2.0, 1.0});

  SimpleLCG lcg;
  SimpleRealUniformDistribution<double> dist{0.0, 1.0};
  // Integer gradients from a few rows give more ties, empty bins and missing values. Feature 1
  // duplicates feature 0.
  for (std::size_t iter = 0; iter < 64; ++iter) {
    NodeHist node{std::vector<GradientPairPrecise>(cuts.TotalBins()), {}};
    for (std::size_t r = 0; r < 12; ++r) {
      GradientPairPrecise g{std::floor(dist(&lcg) * 5.0) - 2.0, std::floor(dist(&lcg) * 2.0) + 1.0};
      node.parent_sum += g;
      bst_bin_t bin = 0;
      for (bst_feature_t f = 0; f < kCols; ++f) {
        if (f != 1) {
          bin = static_cast<bst_bin_t>(dist(&lcg) * (kBins + 1));
        }
        // The extra bin is missing.
        if (bin < kBins) {
          node.hist[ptrs[f] + bin] += g;
        }
      }
    }
    nodes.push_back(node);
  }
  // Non-integer gradients round differently in the forward and the backward scan. Without
  // missing values, the forward sum of the bins equals the parent sum exactly.
  for (std::size_t iter = 0; iter < 32; ++iter) {
    std::vector<GradientPairPrecise> bins(kBins);
    for (auto &bin : bins) {
      bin = {dist(&lcg) * 4.0 - 2.0, dist(&lcg) * 2.0 + 0.1};
    }
    GradientPairPrecise missing;
    if (iter % 2 == 1) {
      missing = {dist(&lcg) * 4.0 - 2.0, dist(&lcg) + 0.1};
    }
    repeat(bins, missing);
  }

  std::size_t n_splits = 0;
  for (std::size_t node_idx = 0; node_idx < nodes.size(); ++node_idx) {
    auto const &node = nodes[node_idx];
    common::Span<GradientPairPrecise const> h{node.hist};
    BoundedHistCollection hist;
    hist.Reset(cuts.TotalBins(), 3);
    // The children reuse the root histogram.
    hist.AllocateHistograms({0, 1, 2});
    for (bst_node_t nidx : {0, 1, 2}) {
      std::copy(node.hist.cbegin(), node.hist.cend(), hist[nidx].begin());
    }

    for (auto const &args : configs) {
      TrainParam param;
      param.UpdateAllowUnknown(args);
      TreeEvaluator tree_evaluator{param, kCols, DeviceOrd::CPU(), 1};
      auto expected =
          ReferenceSplit(param, tree_evaluator.GetEvaluator(), cuts, 0, h, node.parent_sum, {});
      n_splits += expected.loss_chg > 0.0f;
      // Also start from a categorical candidate on the last feature with the best gain. An
      // equal gain on a lower feature replaces it, which clears the categories.
      SplitEntryVec preset;
      preset.loss_chg = expected.loss_chg;
      preset.sindex = kCols - 1;
      preset.is_cat = true;
      preset.cat_bits = {1u};
      auto expected_preset =
          ReferenceSplit(param, tree_evaluator.GetEvaluator(), cuts, 0, h, node.parent_sum, preset);

      for (std::int32_t n_threads : {1, 4}) {
        Context ctx;
        ctx.UpdateAllowUnknown(Args{{"nthread", std::to_string(n_threads)}});
        for (bool use_preset : {false, true}) {
          auto sampler = std::make_shared<common::ColumnSampler>();
          HistEvaluator evaluator{&ctx, &param, info, sampler};
          auto weight = evaluator.InitRoot(GradStats{node.parent_sum});
          std::vector<CPUExpandEntry> entries{{0, 0}};
          entries.front().split = use_preset ? preset : SplitEntryVec{};
          evaluator.EvaluateSplits(hist, cuts, ft, &entries);
          auto const &split = entries.front().split;
          CheckSplit(split, use_preset ? expected_preset : expected, node_idx);
          if (use_preset || !(split.loss_chg > 0.0f)) {
            continue;
          }

          // Split the root to evaluate its children, with the weight bounds of the monotone
          // constraints.
          RegTree tree{1, kCols};
          tree.SetRoot(weight, node.parent_sum.GetHess());
          evaluator.ApplyTreeSplit(entries.front(), &tree);
          std::vector<CPUExpandEntry> children{{tree.LeftChild(0), 1}, {tree.RightChild(0), 1}};
          evaluator.EvaluateSplits(hist, cuts, ft, &children);
          for (std::size_t c = 0; c < children.size(); ++c) {
            auto child_sum = (c == 0 ? split.left_sum : split.right_sum).front();
            auto expected_child = ReferenceSplit(param, evaluator.Evaluator(), cuts,
                                                 children[c].nid, h, child_sum, {});
            CheckSplit(children[c].split, expected_child, node_idx);
          }
        }
      }
    }
  }
  // Most nodes have a split.
  EXPECT_GT(n_splits, nodes.size() * configs.size() / 2);
}
}  // namespace xgboost::tree
