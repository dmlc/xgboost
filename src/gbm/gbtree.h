/**
 * Copyright 2014-2026, XGBoost Contributors
 * \file gbtree.cc
 * \brief gradient boosted tree implementation.
 * \author Tianqi Chen
 */
#ifndef XGBOOST_GBM_GBTREE_H_
#define XGBOOST_GBM_GBTREE_H_

#include <dmlc/omp.h>

#include <algorithm>
#include <cstdint>  // std::int32_t
#include <memory>
#include <numeric>  // for iota
#include <string>
#include <utility>
#include <vector>

#include "../common/kernel.h"  // for DispatchKernel
#include "../common/timer.h"
#include "../predictor/prediction_kernel.h"
#include "../predictor/prediction_shape.h"
#include "../tree/param.h"      // TrainParam
#include "../tree/tree_view.h"  // for WalkTree
#include "gbtree_model.h"
#include "xgboost/base.h"
#include "xgboost/cache.h"
#include "xgboost/data.h"
#include "xgboost/gbm.h"
#include "xgboost/host_device_vector.h"
#include "xgboost/json.h"
#include "xgboost/logging.h"
#include "xgboost/parameter.h"
#include "xgboost/tree_updater.h"

namespace xgboost {
enum class TreeMethod : int {
  kAuto = 0,
  kApprox = 1,
  kExact = 2,
  kHist = 3,
};

// boosting process types
enum class TreeProcessType : int { kDefault = 0, kUpdate = 1 };

// Sampling type for dart weights.
enum class DartSampleType : std::int32_t {
  kUniform = 0,
  kWeighted = 1,
};
}  // namespace xgboost

DECLARE_FIELD_ENUM_CLASS(xgboost::TreeMethod);
DECLARE_FIELD_ENUM_CLASS(xgboost::TreeProcessType);
DECLARE_FIELD_ENUM_CLASS(xgboost::DartSampleType);

namespace xgboost::gbm {
/*! \brief training parameters */
struct GBTreeTrainParam : public XGBoostParameter<GBTreeTrainParam> {
  /*! \brief tree updater sequence */
  std::string updater_seq;
  /*! \brief type of boosting process to run */
  TreeProcessType process_type;
  // tree construction method
  TreeMethod tree_method;
  // declare parameters
  DMLC_DECLARE_PARAMETER(GBTreeTrainParam) {
    DMLC_DECLARE_FIELD(updater_seq).describe("Tree updater sequence.").set_default("");
    DMLC_DECLARE_FIELD(process_type)
        .set_default(TreeProcessType::kDefault)
        .add_enum("default", TreeProcessType::kDefault)
        .add_enum("update", TreeProcessType::kUpdate)
        .describe(
            "Whether to run the normal boosting process that creates new trees,"
            " or to update the trees in an existing model.");
    DMLC_DECLARE_ALIAS(updater_seq, updater);
    DMLC_DECLARE_FIELD(tree_method)
        .set_default(TreeMethod::kAuto)
        .add_enum("auto", TreeMethod::kAuto)
        .add_enum("approx", TreeMethod::kApprox)
        .add_enum("exact", TreeMethod::kExact)
        .add_enum("hist", TreeMethod::kHist)
        .describe("Choice of tree construction method.");
  }
};

/** @brief Dart training parameters */
struct DartTrainParam : public XGBoostParameter<DartTrainParam> {
  DartSampleType sample_type;
  /*! \brief type of normalization algorithm */
  int normalize_type;
  /*! \brief fraction of trees to drop during the dropout */
  float rate_drop;
  /*! \brief whether at least one tree should always be dropped during the dropout */
  bool one_drop;
  /*! \brief probability of skipping the dropout during an iteration */
  float skip_drop;

  DMLC_DECLARE_PARAMETER(DartTrainParam) {
    DMLC_DECLARE_FIELD(sample_type)
        .set_default(DartSampleType::kUniform)
        .add_enum("uniform", DartSampleType::kUniform)
        .add_enum("weighted", DartSampleType::kWeighted)
        .describe("Different types of sampling algorithm.");
    DMLC_DECLARE_FIELD(normalize_type)
        .set_default(0)
        .add_enum("tree", 0)
        .add_enum("forest", 1)
        .describe("Different types of normalization algorithm.");
    DMLC_DECLARE_FIELD(rate_drop)
        .set_range(0.0f, 1.0f)
        .set_default(0.0f)
        .describe("Fraction of trees to drop during the dropout.");
    DMLC_DECLARE_FIELD(one_drop).set_default(false).describe(
        "Whether at least one tree should always be dropped during the dropout.");
    DMLC_DECLARE_FIELD(skip_drop)
        .set_range(0.0f, 1.0f)
        .set_default(0.0f)
        .describe("Probability of skipping the dropout during a boosting iteration.");
  }

  [[nodiscard]] bool HasDropout() const {
    return this->rate_drop != 0.0f || this->one_drop || this->skip_drop != 0.0f;
  }
};

namespace detail {
// From here on, layer becomes concrete trees.
inline std::pair<bst_tree_t, bst_tree_t> LayerToTree(gbm::GBTreeModel const& model,
                                                     bst_layer_t begin, bst_layer_t end) {
  CHECK(!model.iteration_indptr.empty());
  end = end == 0 ? model.BoostedRounds() : end;
  CHECK_LE(end, model.BoostedRounds()) << "Out of range for tree layers.";
  CHECK_GE(begin, 0) << "Out of range for tree layers.";
  CHECK_LE(begin, end) << "Out of range for tree layers.";
  bst_tree_t tree_begin = model.iteration_indptr[begin];
  bst_tree_t tree_end = model.iteration_indptr[end];
  if (model.trees.size() != 0) {
    CHECK_LE(tree_begin, tree_end);
  }
  return {tree_begin, tree_end};
}

// Number of layers in the sequence begin, begin + step, ... that stops before end.
inline bst_layer_t SliceSize(bst_layer_t begin, bst_layer_t end, bst_layer_t step) {
  return (end - begin - 1) / step + 1;
}

// Call fn for each pair of input output tree.  Return true if index is out of bound.
template <typename Func>
bool SliceTrees(bst_layer_t begin, bst_layer_t end, bst_layer_t step, GBTreeModel const& model,
                Func&& fn) {
  end = end == 0 ? model.iteration_indptr.size() : end;
  CHECK_GE(step, 1);
  if (end < begin) {
    return true;
  }
  if (end > model.BoostedRounds()) {
    return true;
  }

  bst_layer_t n_layers = detail::SliceSize(begin, end, step);
  // Index by output layer so that begin + out_l * step stays below end and cannot overflow.
  for (bst_layer_t out_l = 0; out_l < n_layers; ++out_l) {
    bst_layer_t l = begin + out_l * step;
    auto [tree_begin, tree_end] = detail::LayerToTree(model, l, l + 1);
    if (tree_end > static_cast<bst_tree_t>(model.trees.size())) {
      return true;
    }

    for (bst_tree_t tree_idx = tree_begin; tree_idx < tree_end; ++tree_idx) {
      fn(tree_idx, out_l);
    }
  }

  return false;
}
}  // namespace detail

// gradient boosted trees
/**
 * \brief Cached predictions owned by GBTree.
 */
struct PredictionCacheEntry {
  HostDeviceVector<float> predictions;
  // The base margin is part of the predictions. A copy is kept to check that the base margin of the
  // DMatrix has not changed since the predictions were made.
  HostDeviceVector<float> base_margin;
  std::uint32_t version{0};

  PredictionCacheEntry() = default;

  void Update(std::uint32_t v) { version += v; }
  void Reset() { version = 0; }
};

/**
 * \brief A container for GBTree prediction caches.
 */
class PredictionContainer : public DMatrixCache<PredictionCacheEntry> {
  std::size_t static constexpr DefaultSize() { return 64; }

 public:
  PredictionContainer() : DMatrixCache<PredictionCacheEntry>{DefaultSize()} {}
  std::shared_ptr<PredictionCacheEntry> Cache(std::shared_ptr<DMatrix> m, DeviceOrd device) {
    auto p_cache = this->CacheItem(m);
    if (!device.IsCPU()) {
      p_cache->predictions.SetDevice(device);
    }
    return p_cache;
  }
};

class GBTree : public GradientBooster {
 public:
  explicit GBTree(LearnerModelState const* booster_config, Context const* ctx)
      : GradientBooster{ctx}, model_(booster_config, ctx_) {
    monitor_.Init(__func__);
  }

  std::set<std::string> Configure(Args const& cfg) override;
  /**
   * @brief Carry out one iteration of boosting.
   */
  void DoBoost(std::shared_ptr<DMatrix> p_fmat, GradientContainer* in_gpair,
               ObjFunction const* obj) override;

  [[nodiscard]] GBTreeTrainParam const& GetTrainParam() const { return tparam_; }

  void LoadConfig(Json const& in) override;
  void SaveConfig(Json* p_out) const override;

  void SaveModel(Json* p_out) const override;
  void LoadModel(Json const& in) override;

  // slice the trees, out must be already allocated
  void Slice(bst_layer_t begin, bst_layer_t end, bst_layer_t step, GradientBooster* out,
             bool* out_of_bound) const override;

  [[nodiscard]] std::int32_t BoostedRounds() const override { return this->model_.BoostedRounds(); }

  // Test-only accessor. The cache entry is thread-local and must have been initialized by
  // PredictBatch or DoBoost on this thread.
  [[nodiscard]] PredictionCacheEntry const& PredictionCache(DMatrix const* p_fmat) const {
    return *prediction_cache_.Entry(p_fmat);
  }

  std::vector<bst_ulong> PredictBatch(std::shared_ptr<DMatrix> p_fmat,
                                      HostDeviceVector<float>* out_preds, bool training,
                                      bst_layer_t layer_begin, bst_layer_t layer_end) override;

  std::vector<bst_ulong> InplacePredict(std::shared_ptr<DMatrix> p_m, float missing,
                                        HostDeviceVector<float>* out_preds, bst_layer_t layer_begin,
                                        bst_layer_t layer_end) const override;

  void FeatureScore(std::string const& importance_type, common::Span<int32_t const> trees,
                    std::vector<bst_feature_t>* features,
                    std::vector<float>* scores) const override {
    // Because feature with no importance doesn't appear in the return value so
    // we need to set up another pair of vectors to store the values during
    // computation.
    std::vector<size_t> split_counts(this->model_.learner_model_state->num_feature, 0);
    std::vector<float> gain_map(this->model_.learner_model_state->num_feature, 0);
    std::vector<int32_t> tree_idx;
    if (trees.empty()) {
      tree_idx.resize(this->model_.trees.size());
      std::iota(tree_idx.begin(), tree_idx.end(), 0);
      trees = common::Span<int32_t const>(tree_idx);
    }

    auto total_n_trees = model_.trees.size();
    auto add_score = [&](auto fn) {
      for (auto idx : trees) {
        CHECK_LT(idx, total_n_trees) << "Invalid tree index.";
        auto const& tree = *model_.trees[idx];
        tree::WalkTree(tree, [&](auto const& tree, bst_node_t nidx) {
          if (!tree.IsLeaf(nidx)) {
            split_counts[tree.SplitIndex(nidx)]++;
            fn(tree, nidx, tree.SplitIndex(nidx));
          }
          return true;
        });
      }
    };

    if (importance_type == "weight") {
      add_score([&](auto const&, bst_node_t, bst_feature_t split) {
        gain_map[split] = split_counts[split];
      });
    } else if (importance_type == "gain" || importance_type == "total_gain") {
      add_score([&](auto const& tree, bst_node_t nidx, bst_feature_t split) {
        if constexpr (tree::IsScalarTree<decltype(tree)>()) {
          gain_map[split] += tree.Stat(nidx).loss_chg;
        } else {
          gain_map[split] += tree.LossChg(nidx);
        }
      });
    } else if (importance_type == "cover" || importance_type == "total_cover") {
      add_score([&](auto const& tree, bst_node_t nidx, bst_feature_t split) {
        if constexpr (tree::IsScalarTree<decltype(tree)>()) {
          gain_map[split] += tree.Stat(nidx).sum_hess;
        } else {
          gain_map[split] += tree.SumHess(nidx);
        }
      });
    } else {
      LOG(FATAL) << "Unknown feature importance type, expected one of: "
                 << R"({"weight", "total_gain", "total_cover", "gain", "cover"}, got: )"
                 << importance_type;
    }
    if (importance_type == "gain" || importance_type == "cover") {
      for (size_t i = 0; i < gain_map.size(); ++i) {
        gain_map[i] /= std::max(1.0f, static_cast<float>(split_counts[i]));
      }
    }

    features->clear();
    scores->clear();
    for (size_t i = 0; i < split_counts.size(); ++i) {
      if (split_counts[i] != 0) {
        features->push_back(i);
        scores->push_back(gain_map[i]);
      }
    }
  }

  [[nodiscard]] CatContainer const* Cats() const override { return this->model_.Cats(); }

  std::vector<bst_ulong> PredictLeaf(DMatrix* p_fmat, HostDeviceVector<bst_float>* out_preds,
                                     bst_layer_t layer_begin, bst_layer_t layer_end,
                                     bool strict_shape) override {
    auto [tree_begin, tree_end] = detail::LayerToTree(model_, layer_begin, layer_end);
    CHECK_EQ(tree_begin, 0) << "Predict leaf supports only iteration end: [0, "
                               "n_iteration), use model slicing instead.";
    auto it = this->model_.trees.cbegin();
    // There's no good representation for vector leaf for now as the existing shape is:
    // `(n_samples, n_iterations, n_classes, n_trees_in_forest)`. But with vector leaf, we
    // can have mixed tree types and `n_classes` is invalid.
    if (strict_shape &&
        std::any_of(it + tree_begin, it + tree_end, [](std::unique_ptr<RegTree> const& p_tree) {
          return p_tree->IsMultiTarget();
        })) {
      LOG(FATAL)
          << "`strict_shape` with predict leaf is not supported when vector leaf trees are used.";
    }
    common::DispatchKernel<predictor::PredictLeafKernel>(ctx_, p_fmat, out_preds, model_, tree_end);
    auto rounds = layer_end == 0 ? model_.BoostedRounds() : layer_end;
    auto groups = model_.learner_model_state->OutputLength();
    auto forest = rounds == 0 ? static_cast<bst_ulong>(model_.param.num_parallel_tree)
                              : tree_end / (static_cast<bst_ulong>(rounds) * groups);
    return predictor::LeafPredictionShape(p_fmat->Info().num_row_, tree_end, rounds, groups, forest,
                                          strict_shape);
  }

  std::vector<bst_ulong> PredictContribution(DMatrix* p_fmat, HostDeviceVector<float>* out_contribs,
                                             bst_layer_t layer_begin, bst_layer_t layer_end,
                                             bool approximate) override {
    auto [tree_begin, tree_end] = detail::LayerToTree(model_, layer_begin, layer_end);
    CHECK_EQ(tree_begin, 0) << "Predict contribution supports only iteration end: [0, "
                               "n_iteration), using model slicing instead.";
    if (approximate) {
      common::DispatchKernel<predictor::PredictApproxContributionKernel>(
          ctx_, p_fmat, out_contribs, model_, tree_end, model_.TreeWeights());
    } else {
      common::DispatchKernel<predictor::PredictContributionKernel>(
          ctx_, p_fmat, out_contribs, model_, tree_end, model_.TreeWeights());
    }
    return predictor::ContributionPredictionShape(
        p_fmat->Info().num_row_, model_.learner_model_state->num_feature,
        model_.learner_model_state->OutputLength(), false);
  }

  std::vector<bst_ulong> PredictInteractionContributions(DMatrix* p_fmat,
                                                         HostDeviceVector<float>* out_contribs,
                                                         bst_layer_t layer_begin,
                                                         bst_layer_t layer_end,
                                                         bool approximate) override {
    auto [tree_begin, tree_end] = detail::LayerToTree(model_, layer_begin, layer_end);
    CHECK_EQ(tree_begin, 0) << "Predict interaction contribution supports only iteration end: [0, "
                               "n_iteration), using model slicing instead.";
    common::DispatchKernel<predictor::PredictInteractionContributionsKernel>(
        ctx_, p_fmat, out_contribs, model_, tree_end, model_.TreeWeights(), approximate);
    return predictor::ContributionPredictionShape(p_fmat->Info().num_row_,
                                                  model_.learner_model_state->num_feature,
                                                  model_.learner_model_state->OutputLength(), true);
  }

  [[nodiscard]] std::vector<std::string> DumpModel(const FeatureMap& fmap, bool with_stats,
                                                   std::string format) const override {
    return model_.DumpModel(fmap, with_stats, this->ctx_->Threads(), format);
  }

 protected:
  [[nodiscard]] std::vector<float> DropTrees(bool is_training);
  [[nodiscard]] std::size_t NormalizeTrees(std::size_t size_new_trees);

  void BoostNewTrees(GradientContainer* gpair, DMatrix* p_fmat, int bst_group,
                     std::vector<HostDeviceVector<bst_node_t>>* out_position,
                     std::vector<std::unique_ptr<RegTree>>* ret);

  std::vector<RegTree*> InitNewTrees(bst_target_t bst_group, TreesOneGroup* ret);

  // commit new trees all at once
  virtual void CommitModel(TreesOneIter&& new_trees);

  // --- data structure ---
  GBTreeModel model_;
  // training parameter
  GBTreeTrainParam tparam_;
  DartTrainParam dparam_{};
  // Tree training parameter
  tree::TrainParam tree_param_;
  bool specified_updater_{false};
  // the updaters that can be applied to each of tree
  std::vector<std::unique_ptr<TreeUpdater>> updaters_;
  // The leaf position of each row, one for each new tree in a group. The position is negated
  // if the row is sampled out. Kept between iterations to reuse the memory.
  std::vector<HostDeviceVector<bst_node_t>> node_position_;
  // indexes of dropped trees
  std::vector<size_t> idx_drop_;
  mutable PredictionContainer prediction_cache_;
  common::Monitor monitor_;
};

}  // namespace xgboost::gbm

#endif  // XGBOOST_GBM_GBTREE_H_
