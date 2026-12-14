/**
 * Copyright 2026, XGBoost Contributors
 *
 * @brief GPU statistics accumulation for the `refresh` updater.
 */
#include <dmlc/registry.h>  // for DMLC_REGISTRY_FILE_TAG

#include <limits>  // for numeric_limits
#include <vector>  // for vector

#include "../common/cuda_context.cuh"          // for CUDAContext
#include "../common/device_helpers.cuh"        // for LaunchN, ToSpan, CopyDeviceSpanToVector
#include "../common/kernel.h"                  // for KernelRegistration
#include "../predictor/gpu_data_accessor.cuh"  // for SparsePageView
#include "../predictor/predict_fn.h"           // for GetNextNode
#include "param.h"                             // for GradStats
#include "sample_position.h"                   // for SamplePosition
#include "tree_view.h"                         // for ScalarTreeView
#include "updater_refresh.h"
#include "xgboost/data.h"  // for DMatrix, SparsePage

namespace xgboost::tree {
DMLC_REGISTRY_FILE_TAG(updater_refresh_kernel_cuda);
namespace {
// The CPU fills a dense feature vector in row order, so the last entry of a duplicated
// feature wins. Rows are sorted by feature index, so that entry sits just below the upper
// bound. `SparsePageView::GetElement` returns whichever duplicate its search lands on.
// This costs log(row length) per lookup and has no dense fast path.
__device__ float LastValue(predictor::SparsePageView const& page, std::size_t ridx,
                           bst_feature_t fidx) {
  auto const* first = page.d_data.data() + page.d_row_ptr[ridx];
  auto const* lo = first;
  auto const* hi = page.d_data.data() + page.d_row_ptr[ridx + 1];
  while (lo < hi) {
    auto const* mid = lo + (hi - lo) / 2;
    if (mid->index <= fidx) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  if (lo != first && (lo - 1)->index == fidx) {
    return (lo - 1)->fvalue;
  }
  return std::numeric_limits<float>::quiet_NaN();
}

// Inner node = sum of its children. Ids don't order them: pruned ids get reused.
void FoldNode(RegTree* tree, bst_node_t nidx, GradStats* sums) {
  if ((*tree)[nidx].IsLeaf()) {
    return;
  }
  for (auto child : {(*tree)[nidx].LeftChild(), (*tree)[nidx].RightChild()}) {
    FoldNode(tree, child, sums);
    sums[nidx].Add(sums[child]);
  }
}
void FoldLeaves(std::vector<RegTree*> const& trees, std::vector<GradStats>* p_sums) {
  bst_node_t offset = 0;
  for (auto tree : trees) {
    FoldNode(tree, RegTree::kRoot, p_sums->data() + offset);
    offset += tree->NumNodes();
  }
}

std::vector<GradStats> RefreshStatsCUDA(Context const* ctx,
                                        linalg::Matrix<GradientPair> const& in_gpair,
                                        DMatrix* p_fmat, std::vector<RegTree*> const& trees,
                                        common::Span<HostDeviceVector<bst_node_t>> out_position) {
  auto gpair = in_gpair.View(ctx->Device());
  curt::SetDevice(ctx->Ordinal());
  auto n_trees = trees.size();
  auto n_rows = p_fmat->Info().num_row_;

  std::vector<ScalarTreeView> h_views;
  std::vector<bst_node_t> h_offsets;
  std::vector<common::Span<bst_node_t>> h_position;
  bst_node_t n_nodes = 0;
  for (std::size_t t = 0; t < n_trees; ++t) {
    h_views.emplace_back(ctx->Device(), false, trees[t]);
    h_offsets.push_back(n_nodes);
    n_nodes += trees[t]->NumNodes();
    out_position[t].SetDevice(ctx->Device());
    out_position[t].Resize(n_rows);
    h_position.push_back(out_position[t].DeviceSpan());
  }
  dh::device_vector<ScalarTreeView> views{h_views};
  dh::device_vector<bst_node_t> offsets{h_offsets};
  dh::device_vector<common::Span<bst_node_t>> positions{h_position};
  dh::device_vector<GradStats> sums(n_nodes);  // zero-initialized by thrust

  auto s_views = dh::ToSpan(views);
  auto s_offsets = dh::ToSpan(offsets);
  auto s_positions = dh::ToSpan(positions);
  auto s_sums = dh::ToSpan(sums);

  for (auto const& batch : p_fmat->GetBatches<SparsePage>()) {
    predictor::SparsePageView page{ctx, batch, static_cast<bst_feature_t>(p_fmat->Info().num_col_)};
    auto const base_rowid = batch.base_rowid;
    dh::LaunchN(page.NumRows(), ctx->CUDACtx()->Stream(), [=] __device__(std::size_t i) {
      auto const ridx = base_rowid + i;
      auto const g = gpair(ridx, 0);
      for (std::size_t t = 0; t < s_views.size(); ++t) {
        auto const& tree = s_views[t];
        bst_node_t nidx = RegTree::kRoot;
        while (!tree.IsLeaf(nidx)) {
          auto fvalue = LastValue(page, i, tree.SplitIndex(nidx));
          nidx = predictor::GetNextNode<true, true>(tree, nidx, fvalue, tree.cats);
        }
        // Double atomics are order dependent. A segmented reduce would be exact.
        auto* dst = &s_sums[s_offsets[t] + nidx];
        atomicAdd(&dst->sum_grad, static_cast<double>(g.GetGrad()));
        atomicAdd(&dst->sum_hess, static_cast<double>(g.GetHess()));
        s_positions[t][ridx] = SamplePosition::Encode(nidx, true);
      }
    });
  }

  std::vector<GradStats> h_sums(n_nodes);
  dh::CopyDeviceSpanToVector(&h_sums, s_sums);
  // The kernel only sums leaves, inner nodes follow from their children.
  FoldLeaves(trees, &h_sums);
  return h_sums;
}

common::KernelRegistration<RefreshStatsKernel> const kRefreshStatsCUDA{DeviceOrd::kCUDA,
                                                                       &RefreshStatsCUDA};
}  // namespace
}  // namespace xgboost::tree
