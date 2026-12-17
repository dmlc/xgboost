/**
 * Copyright 2020-2026, XGBoost Contributors
 *
 * @brief Split evaluation shared by the scalar and the vector leaf GPU trees.
 */
#ifndef EVALUATE_SPLITS_CUH_
#define EVALUATE_SPLITS_CUH_

#include <algorithm>  // for max
#include <cstddef>    // for size_t
#include <cstdint>    // for uint32_t
#include <memory>     // for unique_ptr
#include <vector>     // for vector

#include "../../common/categorical.h"            // for IsCat
#include "../../common/cuda_pinned_allocator.h"  // for PinnedAllocator
#include "../../common/device_helpers.cuh"       // for PinnedMemory
#include "../../common/device_vector.cuh"        // for DeviceUVector, CachingDeviceUVector
#include "../constraints.cuh"                    // for FeatureInteractionConstraintDevice
#include "../split_evaluator.h"                  // for TreeEvaluator, EvalParam
#include "expand_entry.cuh"                      // for GPUExpandEntry
#include "quantiser.cuh"                         // for GradientQuantiser
#include "xgboost/base.h"                        // for GradientPairInt64
#include "xgboost/context.h"                     // for Context
#include "xgboost/span.h"                        // for Span

namespace xgboost::tree {
// Input for evaluation kernel for each tree node.
struct EvaluateSplitInputs {
  bst_node_t work_id;
  bst_node_t depth;
  bst_node_t
      parent_work_id;  // Node whose winning split defines the allowed features, or -1 at the root.
  // len == n_targets
  common::Span<GradientPairInt64 const> parent_sum;
  common::Span<bst_feature_t const> feature_set;
  // Shape: [n_targets, n_total_bins_per_target]
  common::Span<GradientPairInt64 const> histogram;
};

// Input for evaluation kernel that can be shared by multiple tree nodes.
struct EvaluateSplitSharedInputs {
  // len == n_targets
  common::Span<GradientQuantiser const> roundings;
  // cut pointers
  common::Span<std::uint32_t const> feature_segments;
  // cut values
  float const* feature_values;
  common::Span<FeatureType const> feature_types;
  // Number of bit-field storage elements required for one categorical split.
  std::size_t cat_storage_size{0};
  // Number of histogram bins for one target, across all features.
  bst_bin_t n_total_bins_per_target;
  bst_feature_t max_active_feature;
  EvalParam param;
  bool is_dense{false};

  [[nodiscard]] XGBOOST_DEVICE bst_target_t Targets() const { return roundings.size(); }
  [[nodiscard]] XGBOOST_DEVICE bool IsCategorical(bst_feature_t fidx) const {
    return common::IsCat(this->feature_types, fidx);
  }
  [[nodiscard]] XGBOOST_DEVICE bst_bin_t FeatureBins(bst_feature_t fidx) const {
    return this->feature_segments[fidx + 1] - this->feature_segments[fidx];
  }
  [[nodiscard]] XGBOOST_DEVICE SplitKind FeatSplitKind(bst_feature_t fidx) const {
    if (!this->IsCategorical(fidx)) {
      return SplitKind::kNumerical;
    }
    return common::UseOneHot(this->FeatureBins(fidx), this->param.max_cat_to_onehot)
               ? SplitKind::kOneHot
               : SplitKind::kPartition;
  }
};

/** @brief Evaluator for both scalar and vector leaves. */
class GPUHistEvaluator {
 public:
  // Split applied to the tree, with the IDs of the new children.
  struct NodeSplit {
    bst_node_t work_id;
    bst_node_t left_work_id;
    bst_node_t right_work_id;
    bst_feature_t fidx;
    DefaultDirection dir;
  };

  /** @brief Buffer to access node weights indexed by work ID. */
  struct NodeWeightBuffer {
    // * 3 because of base, left, right weights per node.
    constexpr static std::size_t kWeightsPerNode = 3;

    common::Span<float> weights;
    bst_target_t n_targets;

    // Get the base weight buffer for a node
    [[nodiscard]] XGBOOST_DEVICE common::Span<float> Base(bst_node_t work_id) const {
      return weights.subspan(work_id * n_targets * kWeightsPerNode, n_targets);
    }
    // Get the left child weight buffer for a node
    [[nodiscard]] XGBOOST_DEVICE common::Span<float> Left(bst_node_t work_id) const {
      return weights.subspan(work_id * n_targets * kWeightsPerNode + n_targets, n_targets);
    }
    // Get the right child weight buffer for a node
    [[nodiscard]] XGBOOST_DEVICE common::Span<float> Right(bst_node_t work_id) const {
      return weights.subspan(work_id * n_targets * kWeightsPerNode + n_targets * 2, n_targets);
    }
  };

 private:
  using CatAlloc = common::cuda_impl::PinnedAllocator<CatWordT>;

  [[nodiscard]] bst_target_t Targets() const { return this->tree_evaluator_->Targets(); }

  bst_node_t next_work_id_{1};
  FeatureInteractionConstraintDevice interaction_constraints_;
  std::unique_ptr<TreeEvaluator> tree_evaluator_{nullptr};
  // The caller synchronizes the stream after ApplyTreeSplit before the buffers are reused.
  dh::PinnedMemory h_splits_;
  dh::CachingDeviceUVector<NodeSplit> d_splits_;
  // Persistent buffer for node weights, indexed by work ID.
  dh::DeviceUVector<float> node_weights_;
  // Evaluation workspace, indexed by (node in batch, sampled feature, target).
  dh::DeviceUVector<GradientPairInt64> scan_sums_;
  // Buffer for node gradient sums. Nodes stored in this buffer are valid nodes (exist in
  // the output tree) instead of candidates. Shape: [n_nodes, n_targets]
  dh::DeviceUVector<GradientPairInt64> node_sums_;
  // Winning child sums, indexed by parent work ID until the split is accepted.
  dh::DeviceUVector<GradientPairInt64> split_sums_;
  // Category bit fields for evaluated nodes, indexed by work ID. They must remain valid
  // while candidates are waiting in the loss-guide queue.
  dh::DeviceUVector<CatWordT> split_cats_;
  std::size_t node_cat_storage_size_{0};
  // Host copies of node weights and categories for the scalar tree.
  std::vector<float, common::cuda_impl::PinnedAllocator<float>> h_node_weights_;
  std::vector<CatWordT, CatAlloc> h_split_cats_;
  // Node-local bin indices sorted by the category score, used by partition-based splits.
  dh::DeviceUVector<bst_bin_t> sorted_idx_;
  // Feature index for each bin. Empty when no feature needs partition-based evaluation.
  dh::DeviceUVector<bst_feature_t> feature_idx_;

  // Grow a buffer indexed by work ID to hold up to max_work_id. The size is at least doubled to
  // amortize the allocation for the loss-guide policy, which adds a few nodes at a time.
  template <typename T>
  static void Grow(dh::DeviceUVector<T>* vec, bst_node_t max_work_id, std::size_t n_per_node) {
    auto required = static_cast<std::size_t>(max_work_id + 1) * n_per_node;
    if (vec->size() < required) {
      // Both growth and host transfers can copy slots for unevaluated nodes.
      vec->resize(std::max(required, vec->size() * 2), T{});
    }
  }

 public:
  // Only the bin ranges for partition-based features contain sorted indices.
  common::Span<bst_bin_t const> SortHistogram(Context const* ctx,
                                              common::Span<EvaluateSplitInputs const> d_inputs,
                                              EvaluateSplitSharedInputs const& shared_inputs);
  void Reset(Context const* ctx, common::Span<std::uint32_t const> feature_segments,
             bst_bin_t n_total_bins, common::Span<FeatureType const> feature_types,
             bool has_categorical, TrainParam const& param, bst_target_t n_targets);

  [[nodiscard]] auto GetEvaluator() const { return tree_evaluator_->GetEvaluator<EvalParam>(); }

  /**
   * @brief Evaluate a batch of nodes.
   *
   * @param max_work_id Maximum work ID among the nodes being evaluated. Used to allocate
   *                 weight storage on demand.
   */
  void EvaluateSplits(Context const* ctx, common::Span<EvaluateSplitInputs const> d_inputs,
                      EvaluateSplitSharedInputs const& shared_inputs, bst_node_t max_work_id,
                      common::Span<GPUExpandEntry> out_splits);

  /**
   * @brief Allocate storage for node sums up to the given work ID.
   */
  void AllocNodeSum(bst_node_t work_id) { Grow(&this->node_sums_, work_id, this->Targets()); }
  [[nodiscard]] common::Span<GradientPairInt64> GetNodeSum(bst_node_t work_id) {
    return dh::ToSpan(this->node_sums_).subspan(work_id * this->Targets(), this->Targets());
  }
  [[nodiscard]] common::Span<GradientPairInt64 const> GetSplitSum(bst_node_t work_id) const {
    auto n_targets = this->Targets();
    return dh::ToSpan(this->split_sums_)
        .subspan(static_cast<std::size_t>(work_id) * n_targets, n_targets);
  }
  [[nodiscard]] NodeWeightBuffer GetNodeWeights() {
    return NodeWeightBuffer{dh::ToSpan(this->node_weights_), this->Targets()};
  }
  struct CategoryStorage {
    common::Span<CatWordT const> words;
    std::size_t words_per_node;
    [[nodiscard]] XGBOOST_DEVICE auto operator[](bst_node_t work_id) const {
      return words.subspan(work_id * words_per_node, words_per_node);
    }
  };

  [[nodiscard]] CategoryStorage GetCategories() const {
    return {dh::ToSpan(this->split_cats_), this->node_cat_storage_size_};
  }

  /**
   * @brief Copy node weights and categories in [first_work_id, last_work_id] to the host. The
   *        copy is ordered on the CUDA stream of the context.
   */
  void CopyToHost(Context const* ctx, bst_node_t first_work_id, bst_node_t last_work_id);
  [[nodiscard]] NodeWeightBuffer GetHostNodeWeights() {
    common::Span<float> weights{this->h_node_weights_.data(), this->h_node_weights_.size()};
    return NodeWeightBuffer{weights, this->Targets()};
  }
  [[nodiscard]] CategoryStorage GetHostCategories() const {
    return {this->h_split_cats_, this->node_cat_storage_size_};
  }

  // Update the tree evaluator state and track child gradient sums after the tree expansion.
  void ApplyTreeSplit(Context const* ctx, common::Span<GPUExpandEntry const> h_candidates);
};

}  // namespace xgboost::tree

#endif  // EVALUATE_SPLITS_CUH_
