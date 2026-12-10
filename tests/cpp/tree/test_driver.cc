/**
 * Copyright 2026, XGBoost Contributors
 */
#include <gtest/gtest.h>

#include "../../../src/tree/driver.h"
#include "../../../src/tree/hist/expand_entry.h"
#include "../../../src/tree/param.h"
#include "test_child_hessian.h"
#include "test_empty_pop.h"

namespace xgboost::tree {
namespace {
CPUExpandEntry MakeCPUExpandEntry(bst_node_t nidx, bst_node_t depth, float loss_chg) {
  CPUExpandEntry entry{nidx, depth};
  entry.split.loss_chg = loss_chg;
  entry.split.left_sum.emplace_back(0.0, 2.0);
  entry.split.right_sum.emplace_back(0.0, 2.0);
  return entry;
}
}  // namespace

TEST(QuantileHist, DriverEmptyPopSkipsInvalidGroup) {
  TestDriverEmptyPop<CPUExpandEntry>(MakeCPUExpandEntry);
}

TEST(QuantileHist, DriverChildHessian) {
  TestDriverChildHessian<CPUExpandEntry>([](bst_node_t nidx, bst_node_t depth, double l, double r) {
    auto entry = MakeCPUExpandEntry(nidx, depth, 1.0f);
    entry.split.left_sum[0] = {0.0, l};
    entry.split.right_sum[0] = {0.0, r};
    return entry;
  });
}

TEST(QuantileHist, DriverMultiTargetChildHessian) {
  TrainParam param;
  param.UpdateAllowUnknown(Args{{"min_child_weight", "1"}});
  Driver<CPUExpandEntry> driver{param, {2, 5}};
  auto entry = MakeCPUExpandEntry(0, 0, 1.0f);
  // Both children sum to three across two split targets. Four is the threshold.
  entry.split.left_sum.emplace_back(0.0, 1.0);
  entry.split.right_sum.emplace_back(0.0, 1.0);
  driver.Push(entry);
  auto batch = driver.Pop();
  ASSERT_EQ(batch.accepted.size(), 1);
  EXPECT_TRUE(batch.evaluate.empty());
  entry.split.right_sum[1] = {0.0, 2.0};
  driver.Push(entry);
  EXPECT_EQ(driver.Pop().evaluate.size(), 1);
}

TEST(QuantileHist, DriverRejectsZeroBatchSize) {
  TrainParam param;
  param.UpdateAllowUnknown(Args{});
  EXPECT_THROW((Driver<CPUExpandEntry>{param, {}, 0}), dmlc::Error);
}
}  // namespace xgboost::tree
