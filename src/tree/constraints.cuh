/**
 * Copyright 2019-2026, XGBoost contributors
 *
 * \file Various constraints used in GPU_Hist.
 */
#ifndef XGBOOST_TREE_CONSTRAINTS_CUH_
#define XGBOOST_TREE_CONSTRAINTS_CUH_

#include <cstddef>    // for size_t
#include <cstdint>    // for uint32_t
#include <optional>   // for optional
#include <string>     // for string

#include "../common/bitfield.h"          // for LBitField64
#include "../common/device_helpers.cuh"  // for LaunchKernel
#include "../common/device_vector.cuh"   // for CachingDeviceUVector, device_vector
#include "param.h"                       // for TrainParam
#include "xgboost/span.h"                // for Span

namespace xgboost {
namespace tree {
struct EvaluateSplitInputs;
struct GPUExpandEntry;
}  // namespace tree

namespace detail {
// Each node owns one row of words in device memory.
struct NodeBitFields {
  common::Span<LBitField64::value_type> words;
  std::size_t words_per_node{0};

  [[nodiscard]] XGBOOST_DEVICE bool Allows(bst_node_t parent, bst_feature_t fidx) const {
    return words.empty() || parent < 0 || (*this)[parent].Check(fidx);
  }

  [[nodiscard]] XGBOOST_DEVICE LBitField64 operator[](bst_node_t nidx) const {
    return LBitField64{words.subspan(nidx * words_per_node, words_per_node)};
  }
};

}  // namespace detail

// Feature interaction constraints built for GPU Hist updater.
struct FeatureInteractionConstraintDevice {
  using GroupId = std::uint32_t;

 protected:
  struct State {
    State(Context const* ctx, std::string const& constraints, bst_feature_t n_features);

    // Original parameter string used by Reset to detect a change in group membership.
    std::string constraints;
    // The parsed feature interaction constraints as CSR, with one row per group.
    dh::device_vector<bst_feature_t> members;
    dh::device_vector<std::size_t> group_ptr;
    // Interaction groups for each feature as CSR. For [[0, 1], [1, 2]]:
    //   feature ID       | 0 |  1  | 2 |
    //   groups           | 0 | 0,1 | 1 |
    //   feature_ptr = [0, 1, 3, 4]
    dh::device_vector<GroupId> groups;
    // Device offsets into groups for looking up the groups containing a split feature.
    dh::device_vector<std::size_t> feature_ptr;

    std::size_t n_multiprocessors;
    std::size_t max_groups_per_feature{0};

    // Maximum number of nodes in the current tree.
    bst_node_t n_nodes{0};
    // One fixed-width feature mask per node, stored consecutively on the device.
    dh::DeviceUVector<LBitField64::value_type> node_constraints;
    // One bit per interaction group per node. A set bit means the group contains every
    // split feature on the path to that node. Rows are allocated as the tree grows.
    dh::CachingDeviceUVector<LBitField64::value_type> node_groups;
  };
  // Engaged when interaction constraints are enabled.
  std::optional<State> state_;

 public:
  [[nodiscard]] detail::NodeBitFields FeatureMasks() {
    if (!state_) {
      return {};
    }
    return {dh::ToSpan(state_->node_constraints), LBitField64::ComputeStorageSize(Features())};
  }

  [[nodiscard]] bst_feature_t Features() const;
  FeatureInteractionConstraintDevice() = default;
  FeatureInteractionConstraintDevice(FeatureInteractionConstraintDevice const&) = delete;
  FeatureInteractionConstraintDevice(FeatureInteractionConstraintDevice&&) = default;
  /*! \brief Reset the path masks for a new tree, rebuilding group membership only on change. */
  void Reset(Context const* ctx, tree::TrainParam const& param, bst_feature_t n_features);
  // Store each winning node's outgoing mask for its children.
  void Update(Context const* ctx, common::Span<tree::EvaluateSplitInputs const> inputs,
              common::Span<tree::GPUExpandEntry const> winners, bst_node_t max_nidx);
};

}  // namespace xgboost
#endif  // XGBOOST_TREE_CONSTRAINTS_CUH_
