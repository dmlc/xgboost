/**
 * Copyright 2017-2025, XGBoost Contributors
 */
#include <dmlc/registry.h>  // for DMLC_REGISTRY_LINK_TAG

#include <algorithm>  // for min
#include <cstddef>    // for size_t
#include <cstdint>    // for int32_t
#include <string>     // for string, to_string

#include "../common/common.h"  // for DivRoundUp
#include "../common/kernel.h"
#include "../common/threading_utils.h"  // for ParallelFor
#include "../gbm/gbtree_model.h"        // for GBTreeModel
#include "prediction_kernel.h"
#include "xgboost/base.h"                // for bst_group_t, bst_idx_t
#include "xgboost/context.h"             // for Context
#include "xgboost/data.h"                // for MetaInfo
#include "xgboost/host_device_vector.h"  // for HostDeviceVector
#include "xgboost/learner.h"             // for LearnerModelState
#include "xgboost/linalg.h"              // for Tensor, TensorView
#include "xgboost/logging.h"             // for CHECK_EQ, CHECK_NE, LOG

namespace xgboost::predictor {
namespace {
template <int32_t D>
void ValidateBaseMarginShape(linalg::Tensor<float, D> const& margin, bst_idx_t n_samples,
                             bst_group_t n_groups) {
  // FIXME: Bindings other than Python and R don't have shape.
  std::string expected{"Invalid shape of base_margin. Expected: (" + std::to_string(n_samples) +
                       ", " + std::to_string(n_groups) + ")"};
  CHECK_EQ(margin.Shape(0), n_samples) << expected;
  CHECK_EQ(margin.Shape(1), n_groups) << expected;
}

void AddInterceptCPU(Context const* ctx, linalg::MatrixView<float const> intercept,
                     linalg::MatrixView<float const> tree_sum, linalg::MatrixView<float> predt) {
  CHECK(tree_sum.CContiguous());
  CHECK(predt.CContiguous());
  CHECK(intercept.CContiguous());
  auto const n_samples = predt.Shape(0);
  auto const n_outputs = predt.Shape(1);
  bool const per_row = intercept.Shape(0) != 1;
  bool const per_output = intercept.Shape(1) != 1;
  auto const* in = intercept.Values().data();
  auto const* sum = tree_sum.Values().data();
  auto* out = predt.Values().data();

  // This runs in every boosting iteration, use plain loops that can be vectorized.
  std::size_t constexpr kBlockOfRowsSize = 4096;
  auto const n_blocks = common::DivRoundUp(n_samples, kBlockOfRowsSize);
  auto const n_threads =
      static_cast<std::int32_t>(std::min(static_cast<std::size_t>(ctx->Threads()), n_blocks));
  common::ParallelFor(n_blocks, n_threads, [&](auto block) {
    auto const begin = block * kBlockOfRowsSize;
    auto const end = std::min(begin + kBlockOfRowsSize, n_samples);
    if (per_row) {
      // Base margin, the shape is the same as the prediction.
      for (std::size_t i = begin * n_outputs; i < end * n_outputs; ++i) {
        out[i] = sum[i] + in[i];
      }
    } else if (per_output) {
      for (std::size_t i = begin; i < end; ++i) {
        for (std::size_t j = 0; j < n_outputs; ++j) {
          out[i * n_outputs + j] = sum[i * n_outputs + j] + in[j];
        }
      }
    } else {
      auto const value = in[0];
      for (std::size_t i = begin * n_outputs; i < end * n_outputs; ++i) {
        out[i] = sum[i] + value;
      }
    }
  });
}

common::KernelRegistration<AddInterceptKernel> const kAddInterceptCPU{DeviceOrd::kCPU,
                                                                      &AddInterceptCPU};
}  // namespace

void InitOutPredictions(Context const* ctx, MetaInfo const& info,
                        HostDeviceVector<float>* out_preds, gbm::GBTreeModel const& model) {
  CHECK_NE(model.learner_model_state->num_output_group, 0);

  if (!ctx->Device().IsCPU()) {
    out_preds->SetDevice(ctx->Device());
  }

  // Cannot rely on the Resize to fill as it might skip if the size is already correct.
  auto n = static_cast<size_t>(model.learner_model_state->OutputLength() * info.num_row_);
  out_preds->Resize(n);

  out_preds->Fill(0.0f);

  if (!info.base_margin_.Empty()) {
    ValidateBaseMarginShape(info.base_margin_, info.num_row_,
                            model.learner_model_state->OutputLength());
  }
}

void AddIntercept(Context const* ctx, MetaInfo const& info, HostDeviceVector<float> const& tree_sum,
                  HostDeviceVector<float>* out_preds, gbm::GBTreeModel const& model) {
  out_preds->SetDevice(ctx->Device());
  out_preds->Resize(tree_sum.Size());
  if (out_preds->Empty()) {
    return;
  }
  auto const n_outputs = model.learner_model_state->OutputLength();
  auto sum = linalg::MakeTensorView(ctx, &tree_sum, info.num_row_, n_outputs);
  auto predt = linalg::MakeTensorView(ctx, out_preds, info.num_row_, n_outputs);
  CHECK_EQ(predt.Size(), out_preds->Size());

  if (!info.base_margin_.Empty()) {
    common::DispatchKernel<AddInterceptKernel>(ctx, info.base_margin_.View(ctx->Device()), sum,
                                               predt);
    return;
  }

  // The base score is either a scalar or a vector with one value for each output.
  auto base_score = model.learner_model_state->BaseScore(ctx->Device());
  common::DispatchKernel<AddInterceptKernel>(
      ctx, linalg::MakeTensorView(ctx, base_score.Values(), 1, base_score.Size()), sum, predt);
}

// List of files that will be force linked in static links.
#ifdef XGBOOST_USE_CUDA
DMLC_REGISTRY_LINK_TAG(gpu_predictor);
DMLC_REGISTRY_LINK_TAG(prediction_cuda);
#endif  // XGBOOST_USE_CUDA
DMLC_REGISTRY_LINK_TAG(cpu_predictor);
}  // namespace xgboost::predictor

namespace xgboost::interpretability {
DMLC_REGISTRY_LINK_TAG(shap_cpu);
#ifdef XGBOOST_USE_CUDA
namespace cuda_impl {
DMLC_REGISTRY_LINK_TAG(shap_cuda);
}  // namespace cuda_impl
#endif  // XGBOOST_USE_CUDA
}  // namespace xgboost::interpretability
