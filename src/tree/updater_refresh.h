/**
 * Copyright 2026, XGBoost Contributors
 */
#ifndef XGBOOST_TREE_UPDATER_REFRESH_H_
#define XGBOOST_TREE_UPDATER_REFRESH_H_

#include <vector>  // for vector

#include "../common/common.h"  // for AssertGPUSupport
#include "param.h"             // for GradStats
#include "xgboost/context.h"   // for Context
#include "xgboost/data.h"      // for DMatrix
#include "xgboost/host_device_vector.h"
#include "xgboost/linalg.h"
#include "xgboost/span.h"
#include "xgboost/tree_model.h"  // for RegTree

namespace xgboost::tree::cuda_impl {
/**
 * @brief Walk every row down every tree on the GPU.
 *
 * Writes the encoded leaf of each row into @p out_position and returns the gradient sums of
 * the leaves, indexed by the tree's node offset plus the node id. Inner nodes are left empty.
 */
std::vector<GradStats> RefreshStats(Context const* ctx, DMatrix* p_fmat,
                                    linalg::MatrixView<GradientPair const> gpair,
                                    std::vector<RegTree*> const& trees,
                                    common::Span<HostDeviceVector<bst_node_t>> out_position);

#if !defined(XGBOOST_USE_CUDA)
inline std::vector<GradStats> RefreshStats(Context const*, DMatrix*,
                                           linalg::MatrixView<GradientPair const>,
                                           std::vector<RegTree*> const&,
                                           common::Span<HostDeviceVector<bst_node_t>>) {
  common::AssertGPUSupport();
  return {};
}
#endif  // !defined(XGBOOST_USE_CUDA)
}  // namespace xgboost::tree::cuda_impl
#endif  // XGBOOST_TREE_UPDATER_REFRESH_H_
