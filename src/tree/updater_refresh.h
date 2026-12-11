/**
 * Copyright 2026, XGBoost Contributors
 */
#ifndef XGBOOST_TREE_UPDATER_REFRESH_H_
#define XGBOOST_TREE_UPDATER_REFRESH_H_

#include <vector>  // for vector

#include "param.h"            // for GradStats
#include "xgboost/context.h"  // for Context
#include "xgboost/data.h"     // for DMatrix
#include "xgboost/host_device_vector.h"
#include "xgboost/linalg.h"
#include "xgboost/span.h"
#include "xgboost/tree_model.h"  // for RegTree

namespace xgboost::tree {
/**
 * @brief Per-node gradient sums, indexed by tree node offset + node id. Also writes each
 *        row's encoded leaf to the output position of its tree.
 */
struct RefreshStatsKernel {
  using Signature = std::vector<GradStats>(Context const*, linalg::Matrix<GradientPair> const&,
                                           DMatrix*, std::vector<RegTree*> const&,
                                           common::Span<HostDeviceVector<bst_node_t>>);
};
}  // namespace xgboost::tree
#endif  // XGBOOST_TREE_UPDATER_REFRESH_H_
