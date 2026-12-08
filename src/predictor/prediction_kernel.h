/**
 * Copyright 2026, XGBoost Contributors
 */
#ifndef XGBOOST_PREDICTOR_PREDICTION_KERNEL_H_
#define XGBOOST_PREDICTOR_PREDICTION_KERNEL_H_

#include <memory>  // for shared_ptr
#include <vector>  // for vector

#include "xgboost/base.h"    // for bst_node_t, bst_tree_t
#include "xgboost/linalg.h"  // for MatrixView
#include "xgboost/span.h"    // for Span

namespace xgboost {
class Context;
class DMatrix;
class MetaInfo;
class RegTree;
template <typename T>
class HostDeviceVector;
namespace gbm {
struct GBTreeModel;
}  // namespace gbm

namespace predictor {
/**
 * \brief Add batch predictions to an initialized output vector.
 *
 * Zero tree_end selects all trees. A non-null weights override replaces the model's weights.
 */
struct PredictBatchKernel {
  using Signature = void(Context const*, DMatrix*, HostDeviceVector<float>*,
                         gbm::GBTreeModel const&, bst_tree_t tree_begin, bst_tree_t tree_end,
                         std::vector<float> const* tree_weights_override);
};

/**
 * \brief Initialize predictions and predict directly from a proxy's data adapter.
 *
 * Zero tree_end selects all trees. Uses model tree weights and returns false for
 * an unsupported adapter type. Backends without an implementation fall back to CPU.
 */
struct InplacePredictKernel {
  using Signature = bool(Context const*, std::shared_ptr<DMatrix>, gbm::GBTreeModel const&,
                         float missing, HostDeviceVector<float>*, bst_tree_t tree_begin,
                         bst_tree_t tree_end);
};

/**
 * \brief Resize the output and fill it with zeros, ready to accumulate tree outputs.
 *
 * The base margin or the base score is not included, see @ref AddIntercept.
 */
void InitOutPredictions(Context const* ctx, MetaInfo const& info,
                        HostDeviceVector<float>* out_preds, gbm::GBTreeModel const& model);

/**
 * \brief Add the base margins or the model base score to the accumulated tree outputs.
 *
 * The intercept is added after the trees. Leaf values can be much smaller than the intercept and
 * would be rounded away if they were added to it one by one.
 *
 * \param tree_sum  Accumulated tree outputs. It can be the same vector as the output.
 * \param out_preds Resized to the size of `tree_sum` and overwritten.
 */
void AddIntercept(Context const* ctx, MetaInfo const& info, HostDeviceVector<float> const& tree_sum,
                  HostDeviceVector<float>* out_preds, gbm::GBTreeModel const& model);

/** \brief Write `tree_sum + intercept`. Intercept dimensions of size 1 are broadcast. */
struct AddInterceptKernel {
  using Signature = void(Context const*, linalg::MatrixView<float const> intercept,
                         linalg::MatrixView<float const> tree_sum, linalg::MatrixView<float> predt);
};

/**
 * \brief Add tree leaf values to predictions using known leaf ids.
 *
 * One leaf-id vector per tree. Sampled-out rows encoded with tree::SamplePosition
 * are decoded and included. The output view must be on the dispatch device.
 */
struct PredictFromLeafIdsKernel {
  using Signature = void(Context const*, common::Span<HostDeviceVector<bst_node_t> const>,
                         common::Span<RegTree const*>, linalg::MatrixView<float>);
};
/**
 * \brief Write row-major leaf indices for the first tree_end trees.
 *
 * Zero or a limit larger than the model selects all trees. The output is resized and
 * overwritten; no prediction cache or base margin is used.
 */
struct PredictLeafKernel {
  using Signature = void(Context const*, DMatrix*, HostDeviceVector<float>*,
                         gbm::GBTreeModel const&, bst_tree_t tree_end);
};
/**
 * \brief Write exact SHAP contributions using explicit tree weights.
 *
 * Zero tree_end selects all trees; null tree_weights gives all trees unit weight.
 */
struct PredictContributionKernel {
  using Signature = void(Context const*, DMatrix*, HostDeviceVector<float>*,
                         gbm::GBTreeModel const&, bst_tree_t tree_end,
                         std::vector<float> const* tree_weights);
};
/**
 * \brief Write approximate contributions. CUDA reports this operation as unsupported.
 *
 * Zero tree_end selects all trees; null tree_weights gives all trees unit weight.
 */
struct PredictApproxContributionKernel {
  using Signature = void(Context const*, DMatrix*, HostDeviceVector<float>*,
                         gbm::GBTreeModel const&, bst_tree_t tree_end,
                         std::vector<float> const* tree_weights);
};
/**
 * \brief Write SHAP interaction contributions using explicit tree weights.
 *
 * Zero tree_end selects all trees. CPU supports exact and approximate interactions,
 * but Learner::Predict rejects approximate ones; CUDA supports exact interactions only. Null tree_weights gives all trees unit weight.
 */
struct PredictInteractionContributionsKernel {
  using Signature = void(Context const*, DMatrix*, HostDeviceVector<float>*,
                         gbm::GBTreeModel const&, bst_tree_t tree_end,
                         std::vector<float> const* tree_weights, bool approximate);
};
}  // namespace predictor
}  // namespace xgboost

#endif  // XGBOOST_PREDICTOR_PREDICTION_KERNEL_H_
