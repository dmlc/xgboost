/**
 * Copyright 2026, XGBoost Contributors
 */
#include <gtest/gtest.h>

#include <utility>  // for pair
#include <vector>   // for vector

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
  return entry;
}
}  // namespace

TEST(QuantileHist, DriverEmptyPopSkipsInvalidGroup) {
  TestDriverEmptyPop<CPUExpandEntry>(MakeCPUExpandEntry);
}

TEST(QuantileHist, DriverChildHessian) {
  TestDriverChildHessian<CPUExpandEntry>(MakeCPUExpandEntry);
}

TEST(QuantileHist, DriverWorkspaceCapacity) {
  TrainParam param;
  param.UpdateAllowUnknown(Args{{"grow_policy", "depthwise"}, {"max_leaves", "7"}});
  // Record both the splits and the nodes whose children would be evaluated (and sample columns).
  auto expand = [&](std::size_t capacity) {
    Driver<CPUExpandEntry> driver{param};
    driver.Push(MakeCPUExpandEntry(0, 0, 1.0f));
    std::vector<std::pair<bst_node_t, bool>> splits;
    while (!driver.IsEmpty()) {
      auto parents = driver.Pop(capacity);
      for (auto const& p : parents) {
        auto evaluate = driver.IsChildValid(p);
        splits.emplace_back(p.nid, evaluate);
        if (evaluate) {
          EXPECT_LE(parents.size(), capacity);
          driver.Push(MakeCPUExpandEntry(2 * p.nid + 1, p.depth + 1, 1.0f));
          driver.Push(MakeCPUExpandEntry(2 * p.nid + 2, p.depth + 1, 1.0f));
        }
      }
    }
    return splits;
  };
  std::vector<std::pair<bst_node_t, bool>> expected{{0, true},  {1, true},  {2, true},
                                                    {3, false}, {4, false}, {5, false}};
  EXPECT_EQ(expand(1), expected);
  EXPECT_EQ(expand(256), expected);
}

TEST(QuantileHist, DriverRejectsZeroBatchSize) {
  TrainParam param;
  param.UpdateAllowUnknown(Args{});
  EXPECT_THROW((Driver<CPUExpandEntry>{param, 0}), dmlc::Error);
}
}  // namespace xgboost::tree
