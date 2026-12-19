/**
 * Copyright 2018-2026, XGBoost contributors
 */
#include <algorithm>

#include "cuda_rt_utils.h"
#include "hist_util.cuh"

namespace xgboost::common {
HistogramCuts DeviceSketchWithHessian(Context const* ctx, DMatrix* p_fmat, bst_bin_t max_bin,
                                      Span<float const> hessian) {
  curt::SetDevice(ctx->Ordinal());
  auto const& info = p_fmat->Info();
  // The external-memory ELLPACK builder reads these device spans after sketching.
  info.feature_types.SetDevice(ctx->Device());
  if (!hessian.empty()) {
    CHECK_EQ(hessian.size(), info.num_row_);
  }
  if (!info.IsRanking() && !info.weights_.Empty()) {
    CHECK_EQ(info.weights_.Size(), info.num_row_);
  }
  SketchContainer sketch(info.feature_types, max_bin, info.num_col_, ctx->Device());
  for (auto const& page : p_fmat->GetBatches<SparsePage>()) {
    for (bst_idx_t begin = 0; begin < page.data.Size(); begin += detail::kSketchBatchNumElements) {
      auto end = std::min<bst_idx_t>(page.data.Size(), begin + detail::kSketchBatchNumElements);
      detail::MultiSelectSparse(ctx, page, {begin, end}, info, hessian, max_bin, &sketch);
    }
  }
  return sketch.MakeCuts(ctx);
}
}  // namespace xgboost::common
