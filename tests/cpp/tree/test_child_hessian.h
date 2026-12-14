/**
 * Copyright 2026, XGBoost Contributors
 */
#pragma once

#include <gtest/gtest.h>

#include <cmath>

#include "../../../src/tree/driver.h"
#include "../../../src/tree/param.h"

namespace xgboost::tree {
template <typename ExpandEntryT, typename MakeEntry>
void TestDriverChildHessian(MakeEntry make_entry) {
  TrainParam param;
  param.UpdateAllowUnknown(Args{{"min_child_weight", "1"}, {"max_depth", "3"}});
  for (auto grow_policy : {TrainParam::kDepthWise, TrainParam::kLossGuide}) {
    param.grow_policy = grow_policy;
    Driver<ExpandEntryT> driver{param, 1, 1};
    for (double left : {1.0, 1.5, std::nextafter(2.0, 0.0), 2.0, std::nextafter(2.0, 3.0)}) {
      for (double right : {1.0, 1.5, std::nextafter(2.0, 0.0), 2.0, std::nextafter(2.0, 3.0)}) {
        SCOPED_TRACE(left);
        SCOPED_TRACE(right);
        driver.Push(make_entry(0, 0, left, right));
        auto batch = driver.Pop();
        ASSERT_EQ(batch.accepted.size(), 1);
        EXPECT_EQ(!batch.evaluate.empty(), left >= 2.0 || right >= 2.0);
      }
    }
    driver.Push(make_entry(1, 2, 4.0, 4.0));
    auto batch = driver.Pop();
    ASSERT_EQ(batch.accepted.size(), 1);
    EXPECT_TRUE(batch.evaluate.empty());
  }
  param.max_leaves = 2;
  Driver<ExpandEntryT> driver{param, 1, 1};
  auto entry = make_entry(0, 0, 4.0, 4.0);
  driver.Push(entry);
  auto [accepted, evaluate] = driver.Pop();
  ASSERT_EQ(accepted.size(), 1);
  EXPECT_TRUE(evaluate.empty());

  // The first split could grow children on its own, but the batch exhausts the leaf budget.
  param.max_leaves = 3;
  param.grow_policy = TrainParam::kDepthWise;
  Driver<ExpandEntryT> depthwise{param, 1, 1};
  depthwise.Push(make_entry(1, 1, 4.0, 4.0));
  depthwise.Push(make_entry(2, 1, 4.0, 4.0));
  auto batch = depthwise.Pop();
  EXPECT_EQ(batch.accepted.size(), 2);
  EXPECT_TRUE(batch.evaluate.empty());
}
}  // namespace xgboost::tree
