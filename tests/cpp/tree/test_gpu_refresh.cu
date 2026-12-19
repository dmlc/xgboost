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

#include "../../../src/common/kernel.h"         // for DispatchKernel
#include "../../../src/tree/param.h"            // for TrainParam
#include "../../../src/tree/updater_refresh.h"  // for RefreshStatsKernel
#include "../helpers.h"                         // for GenerateRandomGradients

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

    auto split = [](RegTree* t, bst_node_t nidx, bst_feature_t fidx, bool left) {
      t->Expand({{nidx, fidx, 0.5f, left}, {0.0, 0.0f}, {0.2f, 0.0f}, {0.8f, 0.0f}, 0.0f});
    };
    // Three levels, a mix of default directions.
    RegTree tree{1u, kCols};
    split(&tree, 0, 2, false);
    split(&tree, 1, 3, true);
    // Node 5's children reuse freed ids, so they are smaller than 5.
    RegTree reused{1u, kCols};
    split(&reused, 0, 2, false);
    split(&reused, 1, 3, true);
    split(&reused, 2, 4, false);
    reused.CollapseToLeaf(1, 0.1f);
    split(&reused, 5, 5, true);
    // Reuse hands out ids in reverse, but traversal needs right == left + 1.
    reused[5].SetLeftChild(3);
    reused[5].SetRightChild(4);
    reused[3].SetParent(5, true);
    reused[4].SetParent(5, false);
    ASSERT_LT(reused[5].LeftChild(), 5);

    for (RegTree const* t : {&tree, &reused}) {
      for (bool refresh_leaf : {true, false}) {
        std::vector<bst_node_t> h_pos, d_pos;
        auto h_tree = Refresh(&cpu_ctx, *t, p_fmat.get(), &gpair, refresh_leaf, &h_pos);
        auto d_tree = Refresh(&cuda_ctx, *t, p_fmat.get(), &gpair, refresh_leaf, &d_pos);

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
}

TEST(GPUUpdater, RefreshDeterministic) {
  // Many rows per leaf, so the order of the atomic adds changes between runs. Gradients of
  // very different magnitude make floating point addition order dependent, the sums must
  // not change with it.
  bst_idx_t constexpr kRows = 1 << 18;
  bst_feature_t constexpr kCols = 4;
  Context cpu_ctx;
  auto ctx = MakeCUDACtx(0);
  std::shared_ptr<DMatrix> p_fmat{
      RandomDataGenerator{kRows, kCols, 0.0f}.Seed(3).GenerateDMatrix()};
  auto gpair = GenerateRandomGradients(&cpu_ctx, kRows, 1);
  auto& h_gpair = gpair.Grad()->Data()->HostVector();
  for (std::size_t i = 0; i < h_gpair.size(); ++i) {
    float grad = i % 3 == 0 ? 1e20f : (i % 3 == 1 ? -1e20f : 1.0f);
    h_gpair[i] = GradientPair{grad, h_gpair[i].GetHess()};
  }
  RegTree tree{1u, kCols};
  tree.Expand({{0, 1, 0.5f, true}, {0.0, 0.0f}, {0.2f, 0.0f}, {0.8f, 0.0f}, 0.0f});
  std::vector<RegTree*> trees{&tree};

  auto run = [&] {
    std::vector<HostDeviceVector<bst_node_t>> position(1);
    return common::DispatchKernel<RefreshStatsKernel>(
        &ctx, *gpair.Grad(), p_fmat.get(), trees,
        common::Span<HostDeviceVector<bst_node_t>>{position.data(), position.size()});
  };
  auto first = run();
  for (int i = 0; i < 4; ++i) {
    auto again = run();
    ASSERT_EQ(first.size(), again.size());
    for (std::size_t nidx = 0; nidx < first.size(); ++nidx) {
      ASSERT_EQ(first[nidx].GetGrad(), again[nidx].GetGrad());
      ASSERT_EQ(first[nidx].GetHess(), again[nidx].GetHess());
    }
  }
}
}  // namespace xgboost::tree
