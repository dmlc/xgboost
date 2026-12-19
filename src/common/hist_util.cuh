/**
 * Copyright 2020-2026, XGBoost contributors
 *
 * @brief GPU sketch construction over sliding windows of adapter or CSR data.
 */
#ifndef COMMON_HIST_UTIL_CUH_
#define COMMON_HIST_UTIL_CUH_

#include <algorithm>
#include <cstddef>

#include "hist_util.h"
#include "quantile.cuh"
#include "threading_utils.h"

namespace xgboost::common {
namespace detail {
constexpr bst_idx_t kSketchBatchNumElements = bst_idx_t{1} << 26;

// Summarize one window, including partial rows at either end.
template <typename Batch>
void MultiSelect(Context const* ctx, Batch batch, Range1d window, float missing,
                 MetaInfo const& info, bst_bin_t max_bin, SketchContainer* sketch);

// Summarize a window of stored CSR entries, including partial rows at either end.
void MultiSelectSparse(Context const* ctx, SparsePage const& page, Range1d window,
                       MetaInfo const& info, Span<float const> hessian, bst_bin_t max_bin,
                       SketchContainer* sketch);
}  // namespace detail

/**
 * @brief Compute sketch on DMatrix with GPU and Hessian as weight.
 *
 * @param ctx     Runtime context
 * @param p_fmat  Training feature matrix
 * @param max_bin Maximum number of bins for each feature
 * @param hessian Hessian vector.
 *
 * @return Quantile cuts
 */
HistogramCuts DeviceSketchWithHessian(Context const* ctx, DMatrix* p_fmat, bst_bin_t max_bin,
                                      Span<float const> hessian);

/**
 * @brief Compute sketch on DMatrix with GPU.
 *
 * @param ctx     Runtime context
 * @param p_fmat  Training feature matrix
 * @param max_bin Maximum number of bins for each feature
 *
 * @return Quantile cuts
 */
inline HistogramCuts DeviceSketch(Context const* ctx, DMatrix* p_fmat, bst_bin_t max_bin) {
  return DeviceSketchWithHessian(ctx, p_fmat, max_bin, {});
}

// Keep the window boundaries independent of feature tiling.
template <typename Batch>
void AdapterDeviceSketch(Context const* ctx, Batch batch, bst_bin_t max_bin, MetaInfo const& info,
                         float missing, SketchContainer* sketch) {
  for (bst_idx_t begin = 0; begin < batch.Size(); begin += detail::kSketchBatchNumElements) {
    auto end = std::min<bst_idx_t>(batch.Size(), begin + detail::kSketchBatchNumElements);
    detail::MultiSelect(ctx, batch, {begin, end}, missing, info, max_bin, sketch);
  }
}
}  // namespace xgboost::common
#endif  // COMMON_HIST_UTIL_CUH_
