/**
 * Copyright 2020-2026, XGBoost contributors
 */
#include <gtest/gtest.h>

#include "../../../../src/tree/driver.h"
#include "../../../../src/tree/gpu_hist/expand_entry.cuh"
#include "../../../../src/tree/gpu_hist/quantiser.cuh"
#include "../test_child_hessian.h"
#include "../test_empty_pop.h"

namespace xgboost {
namespace tree {

namespace {
GPUExpandEntry MakeGPUExpandEntry(bst_node_t nidx, bst_node_t depth, float loss_chg) {
  DeviceSplitCandidate split;
  split.loss_chg = loss_chg;
  GPUExpandEntry entry{nidx, depth, split, 1.0, 1.0};
  entry.left_work_id = 2 * nidx + 1;
  return entry;
}
}  // namespace

TEST(GpuHist, DriverDepthWise) {
  TrainParam p;
  p.UpdateAllowUnknown(Args{{"grow_policy", "depthwise"}});

  Driver<GPUExpandEntry> driver(p, 1, 1, 2);
  EXPECT_TRUE(driver.Pop().accepted.empty());
  DeviceSplitCandidate split;
  split.loss_chg = 1.0f;
  GPUExpandEntry root{0, 0, split, 1.0, 1.0};
  driver.Push({root});
  EXPECT_EQ(driver.Pop().accepted.front().work_id, 0);
  driver.Push({MakeGPUExpandEntry(1, 1, split.loss_chg)});
  driver.Push({MakeGPUExpandEntry(2, 1, split.loss_chg)});
  driver.Push({MakeGPUExpandEntry(3, 1, split.loss_chg)});
  driver.Push({MakeGPUExpandEntry(4, 2, split.loss_chg)});
  // Should return 2 entries from level 1
  // as we limited the driver to pop maximum 2 nodes
  auto res = driver.Pop().accepted;
  EXPECT_EQ(res.size(), 2);
  for (auto& e : res) {
    EXPECT_EQ(e.depth, 1);
  }

  // Should now return 1 entry from level 1
  res = driver.Pop().accepted;
  EXPECT_EQ(res.size(), 1);
  EXPECT_EQ(res.at(0).depth, 1);

  res = driver.Pop().accepted;
  EXPECT_EQ(res.at(0).depth, 2);
  EXPECT_TRUE(driver.Pop().accepted.empty());
}

TEST(GpuHist, DriverLossGuided) {
  DeviceSplitCandidate high_gain;
  high_gain.loss_chg = 5.0f;
  DeviceSplitCandidate low_gain = high_gain;
  low_gain.loss_chg = 1.0f;

  TrainParam p;
  p.UpdateAllowUnknown(Args{{"grow_policy", "lossguide"}});

  Driver<GPUExpandEntry> driver(p, 1, 1);
  EXPECT_TRUE(driver.Pop().accepted.empty());
  GPUExpandEntry root{0, 0, high_gain, 1.0, 1.0};
  driver.Push({root});
  EXPECT_EQ(driver.Pop().accepted.front().work_id, 0);
  // Select high gain first
  driver.Push({MakeGPUExpandEntry(1, 1, low_gain.loss_chg)});
  driver.Push({MakeGPUExpandEntry(2, 2, high_gain.loss_chg)});
  auto res = driver.Pop().accepted;
  EXPECT_EQ(res.size(), 1);
  EXPECT_EQ(res[0].work_id, 2);
  res = driver.Pop().accepted;
  EXPECT_EQ(res.size(), 1);
  EXPECT_EQ(res[0].work_id, 1);

  // For equal gains, use evaluation order even if the older candidate has a larger work ID.
  auto older = MakeGPUExpandEntry(1, 1, low_gain.loss_chg);
  older.work_id = 9;
  driver.Push({MakeGPUExpandEntry(2, 1, low_gain.loss_chg)});
  driver.Push({older});
  res = driver.Pop().accepted;
  EXPECT_EQ(res[0].work_id, 9);
  res = driver.Pop().accepted;
  EXPECT_EQ(res[0].work_id, 2);
}

TEST(GpuHist, LossGuidePreparedChildren) {
  auto entry = [](bst_node_t id, float gain, bst_node_t left) {
    auto e = MakeGPUExpandEntry(id, 1, gain);
    e.left_hess = e.right_hess = 2.0;
    e.left_work_id = left;
    return e;
  };
  for (auto leaves : {4, 5}) {
    TrainParam param;
    param.UpdateAllowUnknown(
        Args{{"grow_policy", "lossguide"}, {"max_leaves", std::to_string(leaves)}});
    Driver<GPUExpandEntry> driver{param, 1, 1, EnableLookahead{}};
    driver.Push({entry(1, 10, 3), entry(2, 8, 5)});
    auto [accepted, evaluate] = driver.Pop();
    ASSERT_EQ(accepted.size(), 1);
    EXPECT_EQ(accepted.front().work_id, 1);
    ASSERT_EQ(evaluate.size(), 2);
    EXPECT_EQ(evaluate.back().work_id, 2);
    driver.Push({entry(3, 12, 7), entry(4, 0, 9), entry(5, 20, 11), entry(6, 0, 13)});

    // The highest gain is 20, but its parent (gain 8) has yet to commit.
    auto next = driver.Pop();
    ASSERT_EQ(next.accepted.size(), 1);
    EXPECT_EQ(next.accepted.front().work_id, 3);
    driver.Push({entry(7, leaves == 4 ? 15 : 1, 15), entry(8, 0, 17)});
    if (leaves == 5) {
      ASSERT_EQ(next.evaluate.size(), 2);
      EXPECT_EQ(next.evaluate.back().work_id, 5);
      driver.Push({entry(11, 0, 23), entry(12, 0, 25)});
    }
    auto final = driver.Pop();
    ASSERT_EQ(final.accepted.size(), 1);
    if (leaves == 4) {
      EXPECT_EQ(final.accepted.front().work_id, 7);  // The pending parent stays a leaf.
    } else {
      EXPECT_EQ(final.accepted.front().work_id, 2);
      EXPECT_TRUE(final.evaluate.empty());  // Reuse the two previously evaluated children.
      auto released = driver.Pop();
      ASSERT_EQ(released.accepted.size(), 1);
      EXPECT_EQ(released.accepted.front().work_id, 5);
    }
    EXPECT_TRUE(driver.Pop().accepted.empty());
  }
}

TEST(GpuHist, LossGuideSpeculativeBudget) {
  for (auto max_leaves : {16, 17}) {
    TrainParam param;
    param.UpdateAllowUnknown(Args{{"grow_policy", "lossguide"},
                                  {"max_depth", "12"},
                                  {"max_leaves", std::to_string(max_leaves)}});
    Driver<GPUExpandEntry> driver{param, 1, 1, EnableLookahead{}};
    Driver<GPUExpandEntry> reference{param, 1, 1};
    auto entry = [](bst_node_t id, bst_node_t depth) {
      auto e = MakeGPUExpandEntry(id, depth, (id % 2 ? 100.0f : 1.0f) + depth);
      e.left_hess = e.right_hess = 2.0;
      e.left_work_id = 2 * id + 1;
      return e;
    };
    auto children = [&](std::vector<GPUExpandEntry> const& parents) {
      std::vector<GPUExpandEntry> result;
      for (auto const& p : parents) {
        result.push_back(entry(p.left_work_id, p.depth + 1));
        result.push_back(entry(p.RightWorkId(), p.depth + 1));
      }
      return result;
    };
    driver.Push({entry(0, 0)});
    reference.Push({entry(0, 0)});
    std::set<bst_node_t> pending;
    std::size_t peak = 0;
    bool prepared_descendant = false;
    for (int i = 1; i < max_leaves; ++i) {
      auto [accepted, evaluate] = driver.Pop();
      auto [expected, ordinary] = reference.Pop();
      ASSERT_EQ(accepted.size(), 1);
      ASSERT_EQ(expected.size(), 1);
      auto winner = accepted.front().work_id;
      ASSERT_EQ(winner, expected.front().work_id);
      pending.erase(winner);
      for (auto const& e : evaluate) {
        if (e.work_id == winner) {
          continue;
        }
        EXPECT_TRUE(pending.insert(e.work_id).second);
        prepared_descendant |= pending.count((e.work_id - 1) / 2) != 0;
      }
      peak = std::max(peak, pending.size());
      EXPECT_LE(pending.size(), max_leaves / 2);
      driver.Push(children(evaluate));
      reference.Push(children(ordinary));
    }
    EXPECT_TRUE(prepared_descendant);
    EXPECT_EQ(peak, max_leaves / 2);
    EXPECT_TRUE(driver.Pop().accepted.empty());
  }
}

TEST(GpuHist, DriverChildHessian) {
  TestDriverChildHessian<GPUExpandEntry>([](bst_node_t nidx, bst_node_t depth, double l, double r) {
    auto entry = MakeGPUExpandEntry(nidx, depth, 1.0f);
    entry.left_hess = l;
    entry.right_hess = r;
    return entry;
  });
}

TEST(GpuHist, DriverMultiTargetChildHessian) {
  TrainParam param;
  param.UpdateAllowUnknown(Args{{"min_child_weight", "1"}});
  // Two split targets projected from five outputs. A child needs a total Hessian of four.
  Driver<GPUExpandEntry> driver{param, 2, 5};
  auto entry = MakeGPUExpandEntry(0, 0, 1.0f);
  entry.left_hess = 3.0;
  entry.right_hess = 3.0;
  driver.Push(entry);
  auto [accepted, evaluate] = driver.Pop();
  ASSERT_EQ(accepted.size(), 1);
  EXPECT_TRUE(evaluate.empty());
  entry.work_id = 1;
  entry.right_hess = 4.0;
  driver.Push(entry);
  EXPECT_EQ(driver.Pop().evaluate.size(), 1);
}

TEST(GpuHist, DriverQuantizedChildHessian) {
  TrainParam param;
  param.UpdateAllowUnknown(Args{{"min_child_weight", "1"}});
  Driver<GPUExpandEntry> driver{param, 1, 1};
  auto entry = MakeGPUExpandEntry(0, 0, 1.0f);
  GradientQuantiser quantiser{{8.0, 8.0}, {0.125, 0.125}};
  for (auto left : {15, 16, 17}) {
    for (auto right : {15, 16, 17}) {
      auto left_sum = quantiser.ToFloatingPoint(GradientPairInt64{0, left});
      auto right_sum = quantiser.ToFloatingPoint(GradientPairInt64{0, right});
      entry.left_hess = left_sum.GetHess();
      entry.right_hess = right_sum.GetHess();
      driver.Push(entry);
      auto batch = driver.Pop();
      ASSERT_EQ(batch.accepted.size(), 1);
      EXPECT_EQ(!batch.evaluate.empty(), left >= 16 || right >= 16);
    }
  }
}

TEST(GpuHist, DriverEmptyPopSkipsInvalidGroup) {
  TestDriverEmptyPop<GPUExpandEntry>(MakeGPUExpandEntry);
}
}  // namespace tree
}  // namespace xgboost
