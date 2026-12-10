/**
 * Copyright 2026, XGBoost contributors
 */
#include <gtest/gtest.h>
#include <xgboost/gradient.h>      // for GradientContainer
#include <xgboost/task.h>          // for ObjInfo
#include <xgboost/tree_model.h>    // for RegTree
#include <xgboost/tree_updater.h>  // for TreeUpdater

#include <memory>  // for unique_ptr
#include <vector>  // for vector

#include "../../../src/tree/param.h"  // for TrainParam
#include "../helpers.h"               // for GenerateRandomGradients

namespace xgboost::tree {
namespace {
// Refresh a copy of the tree with the given device and return it with the leaf positions.
std::unique_ptr<RegTree> Refresh(Context const* ctx, RegTree const& tree, DMatrix* p_fmat,
                                 GradientContainer* gpair, bool refresh_leaf,
                                 std::vector<bst_node_t>* position) {
  ObjInfo task{ObjInfo::kRegression};
  std::unique_ptr<TreeUpdater> refresher{TreeUpdater::Create("refresh", ctx, &task)};
  TrainParam param;
  param.UpdateAllowUnknown(Args{{"refresh_leaf", refresh_leaf ? "1" : "0"}});

  std::unique_ptr<RegTree> out{tree.Copy()};
  std::vector<HostDeviceVector<bst_node_t>> h_position(1);
  refresher->Update(&param, gpair, p_fmat, h_position, {out.get()});
  *position = h_position[0].ConstHostVector();
  return out;
}
}  // namespace

TEST(GPUUpdater, RefreshMatchesCPU) {
  bst_idx_t constexpr kRows = 1024;
  bst_feature_t constexpr kCols = 8;
  Context cpu_ctx;
  auto cuda_ctx = MakeCUDACtx(0);

  for (float sparsity : {0.0f, 0.3f}) {
    std::shared_ptr<DMatrix> p_fmat{
        RandomDataGenerator{kRows, kCols, sparsity}.Seed(3).GenerateDMatrix()};
    auto gpair = GenerateRandomGradients(&cpu_ctx, kRows, 1);

    // Three levels, a mix of default directions.
    RegTree tree{1u, kCols};
    tree.Expand({{0, 2, 0.5f, false}, {0.0, 0.0f}, {0.2f, 0.0f}, {0.8f, 0.0f}, 0.0f});
    tree.Expand({{1, 3, 0.5f, true}, {0.0, 0.0f}, {0.2f, 0.0f}, {0.8f, 0.0f}, 0.0f});

    for (bool refresh_leaf : {true, false}) {
      std::vector<bst_node_t> h_pos, d_pos;
      auto h_tree = Refresh(&cpu_ctx, tree, p_fmat.get(), &gpair, refresh_leaf, &h_pos);
      auto d_tree = Refresh(&cuda_ctx, tree, p_fmat.get(), &gpair, refresh_leaf, &d_pos);

      ASSERT_EQ(h_pos, d_pos);
      ASSERT_EQ(h_tree->NumNodes(), d_tree->NumNodes());
      for (bst_node_t nidx = 0; nidx < h_tree->NumNodes(); ++nidx) {
        ASSERT_NEAR(h_tree->Stat(nidx).sum_hess, d_tree->Stat(nidx).sum_hess, 1e-4);
        ASSERT_NEAR(h_tree->Stat(nidx).base_weight, d_tree->Stat(nidx).base_weight, 1e-5);
        ASSERT_NEAR(h_tree->Stat(nidx).loss_chg, d_tree->Stat(nidx).loss_chg, 1e-4);
        if ((*h_tree)[nidx].IsLeaf()) {
          ASSERT_NEAR((*h_tree)[nidx].LeafValue(), (*d_tree)[nidx].LeafValue(), 1e-5);
        }
      }
    }
  }
}
}  // namespace xgboost::tree
