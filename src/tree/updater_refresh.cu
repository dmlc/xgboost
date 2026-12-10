/**
 * Copyright 2026, XGBoost Contributors
 *
 * @brief GPU statistics accumulation for the `refresh` updater.
 */
#include <vector>  // for vector

#include "../common/cuda_context.cuh"    // for CUDAContext
#include "../common/device_helpers.cuh"  // for LaunchN, ToSpan, CopyDeviceSpanToVector
#include "../predictor/gpu_data_accessor.cuh"  // for SparsePageView
#include "../predictor/predict_fn.h"           // for GetNextNode
#include "param.h"                             // for GradStats
#include "sample_position.h"                   // for SamplePosition
#include "tree_view.h"                         // for ScalarTreeView
#include "updater_refresh.h"
#include "xgboost/data.h"  // for DMatrix, SparsePage

namespace xgboost::tree::cuda_impl {
std::vector<GradStats> RefreshStats(Context const* ctx, DMatrix* p_fmat,
                                    linalg::MatrixView<GradientPair const> gpair,
                                    std::vector<RegTree*> const& trees,
                                    common::Span<HostDeviceVector<bst_node_t>> out_position) {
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
    predictor::SparsePageView page{ctx, batch, p_fmat->Info().num_col_};
    auto const base_rowid = batch.base_rowid;
    dh::LaunchN(page.NumRows(), ctx->CUDACtx()->Stream(), [=] XGBOOST_DEVICE(std::size_t i) {
      auto const ridx = base_rowid + i;
      auto const g = gpair(ridx, 0);
      for (std::size_t t = 0; t < s_views.size(); ++t) {
        auto const& tree = s_views[t];
        bst_node_t nidx = RegTree::kRoot;
        while (!tree.IsLeaf(nidx)) {
          auto fvalue = page.GetElement(i, tree.SplitIndex(nidx));
          nidx = predictor::GetNextNode<true, true>(tree, nidx, fvalue, tree.cats);
        }
        // ponytail: double atomics are order dependent, so results can differ in the last
        // bits between runs. Assign leaves first and use a segmented reduce to make it exact.
        auto* dst = &s_sums[s_offsets[t] + nidx];
        atomicAdd(&dst->sum_grad, static_cast<double>(g.GetGrad()));
        atomicAdd(&dst->sum_hess, static_cast<double>(g.GetHess()));
        s_positions[t][ridx] = SamplePosition::Encode(nidx, true);
      }
    });
  }

  std::vector<GradStats> h_sums(n_nodes);
  dh::CopyDeviceSpanToVector(&h_sums, s_sums);
  return h_sums;
}
}  // namespace xgboost::tree::cuda_impl
