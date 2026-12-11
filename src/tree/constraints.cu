/**
 * Copyright 2019-2026, XGBoost contributors
 */
#include <algorithm>     // for max, min
#include <cuda/std/bit>  // for bit_ceil
#include <limits>        // for numeric_limits
#include <string>        // for string
#include <vector>        // for vector

#include "../common/cuda_context.cuh"  // for CUDAContext
#include "../common/cuda_rt_utils.h"   // for GetMpCnt
#include "../common/device_helpers.cuh"
#include "constraints.cuh"
#include "constraints.h"
#include "gpu_hist/evaluate_splits.cuh"
#include "param.h"
#include "xgboost/logging.h"
#include "xgboost/span.h"

namespace xgboost {

FeatureInteractionConstraintDevice::State::State(Context const* ctx, std::string const& spec,
                                                 bst_feature_t n_features)
    : constraints{spec}, n_multiprocessors(curt::GetMpCnt(ctx->Ordinal())) {
  std::vector<std::vector<bst_feature_t>> sets;
  ParseInteractionConstraint(spec, &sets);
  CHECK_LE(sets.size(), std::numeric_limits<GroupId>::max());

  std::vector<bst_feature_t> h_members;
  std::vector<std::size_t> h_group_ptr{0};
  std::vector<std::vector<GroupId>> by_feature(n_features);
  for (GroupId gid = 0; gid < sets.size(); ++gid) {
    auto const& set = sets[gid];
    h_members.insert(h_members.end(), set.begin(), set.end());
    h_group_ptr.push_back(h_members.size());
    for (auto f : set) {
      auto& ids = by_feature.at(f);
      if (ids.empty() || ids.back() != gid) {
        ids.push_back(gid);
      }
    }
  }

  std::vector<GroupId> h_groups;
  std::vector<std::size_t> h_feature_ptr;
  h_feature_ptr.reserve(by_feature.size() + 1);
  h_feature_ptr.push_back(0);
  for (auto const& ids : by_feature) {
    max_groups_per_feature = std::max(max_groups_per_feature, ids.size());
    h_groups.insert(h_groups.end(), ids.begin(), ids.end());
    h_feature_ptr.push_back(h_groups.size());
  }

  auto stream = ctx->CUDACtx()->Stream();
  dh::CopyTo(h_feature_ptr, &feature_ptr, stream);
  dh::CopyTo(h_members, &members, stream);
  dh::CopyTo(h_group_ptr, &group_ptr, stream);
  dh::CopyTo(h_groups, &groups, stream);
  stream.Sync();
}

bst_feature_t FeatureInteractionConstraintDevice::Features() const {
  return state_ ? static_cast<bst_feature_t>(state_->feature_ptr.size() - 1) : 0;
}

void FeatureInteractionConstraintDevice::Reset(Context const* ctx, tree::TrainParam const& param,
                                               bst_feature_t n_features) {
  auto const& spec = param.interaction_constraints;
  if (spec.empty()) {
    state_.reset();
    return;
  }
  if (!state_ || state_->constraints != spec || this->Features() != n_features) {
    state_.emplace(ctx, spec, n_features);
  }

  auto n_words = LBitField64::ComputeStorageSize(this->Features());
  state_->node_constraints.clear();
  state_->node_constraints.resize(param.MaxNodes() * n_words, 0, ctx->CUDACtx()->Stream());
  state_->node_groups.clear();
}

// Warps process interaction groups independently, including groups of the same winner.
__global__ void UpdateInteractionConstraints(
    common::Span<tree::EvaluateSplitInputs const> inputs,
    common::Span<tree::GPUExpandEntry const> winners, common::Span<std::size_t const> feature_ptr,
    common::Span<FeatureInteractionConstraintDevice::GroupId const> groups,
    common::Span<std::size_t const> group_ptr, common::Span<bst_feature_t const> members,
    detail::NodeBitFields group_masks, detail::NodeBitFields feature_masks) {
  auto const& winner = winners[blockIdx.x];
  if (!(winner.split.loss_chg > 0.0f)) {
    return;
  }
  auto feature = winner.findex;
  auto parent = inputs[blockIdx.x].parent_work_id;
  auto features_out = feature_masks[winner.work_id];
  if (blockIdx.y == 0 && threadIdx.x == 0) {
    // A feature outside all groups can still be used repeatedly.
    features_out.Set(feature);
  }
  auto groups_out = group_masks[winner.work_id];
  constexpr auto kWarpSize = dh::WarpThreads();
  auto lane = threadIdx.x % kWarpSize;
  auto warps_per_block = blockDim.x / kWarpSize;
  auto warp = blockIdx.y * warps_per_block + threadIdx.x / kWarpSize;
  for (auto i = feature_ptr[feature] + warp; i < feature_ptr[feature + 1];
       i += gridDim.y * warps_per_block) {
    auto group = groups[i];
    if (parent >= 0 && !group_masks[parent].Check(group)) {
      continue;
    }
    if (lane == 0) {
      groups_out.Set(group);
    }
    for (auto j = group_ptr[group] + lane; j < group_ptr[group + 1]; j += kWarpSize) {
      features_out.Set(members[j]);
    }
  }
}

void FeatureInteractionConstraintDevice::Update(
    Context const* ctx, common::Span<tree::EvaluateSplitInputs const> inputs,
    common::Span<tree::GPUExpandEntry const> winners, bst_node_t max_work_id) {
  if (!state_ || inputs.empty()) {
    return;
  }
  auto& state = *state_;
  CHECK_EQ(inputs.size(), winners.size());
  // Work IDs can exceed the final model's node count.
  auto n_nodes = static_cast<std::size_t>(max_work_id) + 1;
  auto capacity = cuda::std::bit_ceil(n_nodes);
  auto feature_words = LBitField64::ComputeStorageSize(this->Features());
  auto group_words = LBitField64::ComputeStorageSize(state.group_ptr.size() - 1);
  auto stream = ctx->CUDACtx()->Stream();
  if (state.node_constraints.size() < n_nodes * feature_words) {
    state.node_constraints.resize(capacity * feature_words, 0, stream);
  }
  if (state.node_groups.size() < n_nodes * group_words) {
    state.node_groups.resize(capacity * group_words, 0, stream);
  }
  detail::NodeBitFields group_masks{dh::ToSpan(state.node_groups), group_words};
  constexpr std::size_t kThreads = 256;
  auto group_tiles = common::DivRoundUp(state.max_groups_per_feature, kThreads / dh::WarpThreads());
  // Spread small batches over the GPU without multiplying large batches by the maximum overlap.
  auto block_budget = common::DivRoundUp(state.n_multiprocessors, inputs.size());
  auto tiles = std::clamp(group_tiles, std::size_t{1}, block_budget);
  dim3 grid{static_cast<unsigned>(inputs.size()), static_cast<unsigned>(tiles)};
  dh::LaunchKernel{grid, kThreads, 0, stream}(  // NOLINT
      UpdateInteractionConstraints, inputs, winners, dh::ToSpan(state.feature_ptr),
      dh::ToSpan(state.groups), dh::ToSpan(state.group_ptr), dh::ToSpan(state.members), group_masks,
      FeatureMasks());
}
}  // namespace xgboost
