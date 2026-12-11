/**
 * Copyright 2014-2026, XGBoost Contributors
 * \file updater_refresh.cc
 * \brief refresh the statistics and leaf value on the tree on the dataset
 * \author Tianqi Chen
 */
#include "updater_refresh.h"  // for cuda_impl::RefreshStats

#include <limits>
#include <utility>  // for as_const
#include <vector>

#include "../collective/allreduce.h"
#include "../common/threading_utils.h"
#include "../predictor/predict_fn.h"
#include "../tree/tree_view.h"  // for ScalarTreeView
#include "./param.h"
#include "./split_gain.h"  // for CalcGain, CalcWeight
#include "sample_position.h"
#include "xgboost/gradient.h"  // for GradientContainer
#include "xgboost/json.h"
#include "xgboost/tree_updater.h"

namespace xgboost::tree {

DMLC_REGISTRY_FILE_TAG(updater_refresh);

/*! \brief pruner that prunes a tree after growing finishes */
class TreeRefresher : public TreeUpdater {
 public:
  explicit TreeRefresher(Context const *ctx) : TreeUpdater(ctx) {}
  std::set<std::string> Configure(const Args &) override { return {}; }
  void LoadConfig(Json const &) override {}
  void SaveConfig(Json *) const override {}

  [[nodiscard]] char const *Name() const override { return "refresh"; }
  [[nodiscard]] bool CanModifyTree() const override { return true; }
  // Update the tree, do pruning
  void Update(TrainParam const *param, GradientContainer *in_gpair, DMatrix *p_fmat,
              common::Span<HostDeviceVector<bst_node_t>> out_position,
              const std::vector<RegTree *> &trees) override {
    if (trees.size() == 0) {
      return;
    }
    CHECK(!param->HasMonotone())
        << "Monotonic constraint is not supported by the `refresh` updater.";

    auto gpair = in_gpair->Grad();
    CHECK_EQ(gpair->Shape(1), 1) << MTNotImplemented();
    CHECK_EQ(out_position.size(), trees.size());
    std::vector<GradStats> sum_grad;
    if (ctx_->IsCUDA()) {
      sum_grad = cuda_impl::RefreshStats(ctx_, p_fmat, std::as_const(*gpair).View(ctx_->Device()),
                                         trees, out_position);
      FoldLeaves(trees, &sum_grad);
    } else {
      sum_grad = this->CPUStats(*gpair, p_fmat, out_position, trees);
    }

    // Synchronize the aggregated result.
    // x2 for gradient and hessian.
    auto rc = collective::Allreduce(
        ctx_, linalg::MakeVec(&sum_grad.data()->sum_grad, sum_grad.size() * 2),
        collective::Op::kSum);
    collective::SafeColl(rc);
    bst_node_t offset = 0;
    for (auto tree : trees) {
      this->Refresh(param, dmlc::BeginPtr(sum_grad) + offset, 0, tree);
      offset += tree->NumNodes();
    }
  }

 private:
  std::vector<GradStats> CPUStats(linalg::Matrix<GradientPair> const &gpair, DMatrix *p_fmat,
                                  common::Span<HostDeviceVector<bst_node_t>> out_position,
                                  const std::vector<RegTree *> &trees) {
    const std::vector<GradientPair> &gpair_h = gpair.Data()->ConstHostVector();
    // Thread local variables.
    std::vector<std::vector<GradStats>> stemp;
    std::vector<RegTree::FVec> fvec_temp;
    // setup temp space for each thread
    const int nthread = ctx_->Threads();
    fvec_temp.resize(nthread, RegTree::FVec());
    stemp.resize(nthread, std::vector<GradStats>());

    bst_node_t num_nodes = 0;
    for (auto tree : trees) {
      num_nodes += tree->NumNodes();
    }
    common::ParallelFor(nthread, nthread, [&](auto tid) {
      stemp[tid].resize(num_nodes);
      std::fill(stemp[tid].begin(), stemp[tid].end(), GradStats{});
      fvec_temp[tid].Init(trees.front()->NumFeatures());
    });

    const MetaInfo &info = p_fmat->Info();
    std::vector<std::vector<bst_node_t> *> h_position(trees.size());
    for (std::size_t i = 0; i < trees.size(); ++i) {
      auto &position = out_position[i].HostVector();
      position.resize(info.num_row_);
      h_position[i] = &position;
    }

    // start accumulating statistics
    for (const auto &batch : p_fmat->GetBatches<SparsePage>()) {
      auto page = batch.GetView();
      CHECK_LT(batch.Size(), std::numeric_limits<unsigned>::max());
      common::ParallelFor(
          batch.Size(), ctx_->Threads(), common::WithWorker([&](auto i, common::Worker worker) {
            SparsePage::Inst inst = page[i];
            const int tid = worker.Id();
            const auto ridx = static_cast<bst_uint>(batch.base_rowid + i);
            RegTree::FVec &feats = fvec_temp[tid];
            feats.Fill(inst);
            bst_node_t offset = 0;
            for (std::size_t tree_idx = 0; tree_idx < trees.size(); ++tree_idx) {
              auto tree = trees[tree_idx];
              auto leaf =
                  AddStats(*tree, feats, gpair_h, info, ridx, dmlc::BeginPtr(stemp[tid]) + offset);
              (*h_position[tree_idx])[ridx] = SamplePosition::Encode(leaf, true);
              offset += tree->NumNodes();
            }
            feats.Drop();
          }));
    }

    // aggregate the statistics
    common::ParallelFor(num_nodes, ctx_->Threads(), [&](int nid) {
      for (int tid = 1; tid < nthread; ++tid) {
        stemp[0][nid].Add(stemp[tid][nid]);
      }
    });
    return std::move(stemp[0]);
  }
  // Inner node = sum of its children. Ids don't order them: pruned ids get reused.
  static void FoldNode(RegTree *tree, bst_node_t nidx, GradStats *sums) {
    if ((*tree)[nidx].IsLeaf()) {
      return;
    }
    for (auto child : {(*tree)[nidx].LeftChild(), (*tree)[nidx].RightChild()}) {
      FoldNode(tree, child, sums);
      sums[nidx].Add(sums[child]);
    }
  }
  static void FoldLeaves(const std::vector<RegTree *> &trees, std::vector<GradStats> *p_sums) {
    bst_node_t offset = 0;
    for (auto tree : trees) {
      FoldNode(tree, RegTree::kRoot, p_sums->data() + offset);
      offset += tree->NumNodes();
    }
  }
  inline static bst_node_t AddStats(const RegTree &tree, const RegTree::FVec &feat,
                                    const std::vector<GradientPair> &gpair, const MetaInfo &,
                                    const bst_uint ridx, GradStats *gstats) {
    // start from groups that belongs to current data
    auto pid = RegTree::kRoot;
    gstats[pid].Add(gpair[ridx]);
    // traverse tree
    auto sc_tree = tree.HostScView();
    while (!sc_tree.IsLeaf(pid)) {
      unsigned split_index = sc_tree.SplitIndex(pid);
      pid = predictor::GetNextNode<true, true>(sc_tree, pid, feat.GetFvalue(split_index),
                                               sc_tree.cats);
      gstats[pid].Add(gpair[ridx]);
    }
    return pid;
  }
  void Refresh(TrainParam const *param, const GradStats *gstats, int nid, RegTree *p_tree) {
    RegTree &tree = *p_tree;
    tree.Stat(nid).base_weight = static_cast<bst_float>(CalcWeight(*param, gstats[nid]));
    tree.Stat(nid).sum_hess = static_cast<bst_float>(gstats[nid].sum_hess);
    if (tree[nid].IsLeaf()) {
      if (param->refresh_leaf) {
        tree[nid].SetLeaf(tree.Stat(nid).base_weight * param->learning_rate);
      }
    } else {
      tree.Stat(nid).loss_chg =
          static_cast<bst_float>(xgboost::tree::CalcGain(*param, gstats[tree[nid].LeftChild()]) +
                                 xgboost::tree::CalcGain(*param, gstats[tree[nid].RightChild()]) -
                                 xgboost::tree::CalcGain(*param, gstats[nid]));
      this->Refresh(param, gstats, tree[nid].LeftChild(), p_tree);
      this->Refresh(param, gstats, tree[nid].RightChild(), p_tree);
    }
  }
};

XGBOOST_REGISTER_TREE_UPDATER(TreeRefresher, "refresh")
    .describe("Refresher that refreshes the weight and statistics according to data.")
    .set_body([](Context const *ctx, auto) { return new TreeRefresher(ctx); });
}  // namespace xgboost::tree
