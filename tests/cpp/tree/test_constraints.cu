/**
 * Copyright 2019-2026, XGBoost contributors
 */
#include <gtest/gtest.h>
#include <thrust/copy.h>
#include <thrust/device_vector.h>

#include <cstdint>
#include <set>
#include <string>

#include "../../../src/common/device_helpers.cuh"
#include "../../../src/tree/constraints.cuh"
#include "../../../src/tree/constraints.h"
#include "../../../src/tree/gpu_hist/evaluate_splits.cuh"
#include "../../../src/tree/param.h"
#include "../helpers.h"  // MakeCUDACtx

namespace xgboost {
namespace {

struct FConstraintWrapper : public FeatureInteractionConstraintDevice {
  dh::device_vector<GroupId> const& GetDSets() const { return state_->groups; }
  auto const& GetSetsPtr() const { return state_->feature_ptr; }

  void Split(Context const* ctx, bst_node_t parent, bst_node_t nidx, bst_feature_t fidx) {
    tree::EvaluateSplitInputs input{};
    input.parent_work_id = parent;
    input.work_id = nidx;
    tree::GPUExpandEntry winner{};
    winner.work_id = nidx;
    winner.findex = fidx;
    winner.split.loss_chg = 1.0f;
    dh::device_vector<tree::EvaluateSplitInputs> inputs(1, input);
    dh::device_vector<tree::GPUExpandEntry> winners(1, winner);
    Update(ctx, dh::ToSpan(inputs), dh::ToSpan(winners), nidx);
    ctx->CUDACtx()->Stream().Sync();
  }
};

std::string GetConstraintsStr() {
  std::string const constraints_str = R"constraint([[1, 2], [3, 4, 5]])constraint";
  return constraints_str;
}

tree::TrainParam GetParameter() {
  Args args{{"interaction_constraints", GetConstraintsStr()}};
  tree::TrainParam param;
  param.Init(args);
  return param;
}

void CompareBitField(LBitField64 d_field, std::set<uint32_t> positions) {
  std::vector<LBitField64::value_type> h_field_storage(d_field.Bits().size());
  thrust::copy(
      thrust::device_ptr<LBitField64::value_type>(d_field.Bits().data()),
      thrust::device_ptr<LBitField64::value_type>(d_field.Bits().data() + d_field.Bits().size()),
      h_field_storage.data());
  LBitField64 h_field{{h_field_storage.data(), h_field_storage.data() + h_field_storage.size()}};

  for (size_t i = 0; i < h_field.Capacity(); ++i) {
    if (positions.find(i) != positions.cend()) {
      ASSERT_TRUE(h_field.Check(i));
    } else {
      ASSERT_FALSE(h_field.Check(i));
    }
  }
}

}  // anonymous namespace

TEST(GPUFeatureInteractionConstraint, Init) {
  auto ctx = MakeCUDACtx(0);
  {
    bst_feature_t constexpr kFeatures = 6;
    tree::TrainParam param = GetParameter();
    FConstraintWrapper constraints;
    constraints.Reset(&ctx, param, kFeatures);
    ASSERT_EQ(constraints.Features(), kFeatures);
    auto masks = constraints.FeatureMasks();
    for (bst_node_t nidx = 0; nidx < param.MaxNodes(); ++nidx) {
      CompareBitField(masks[nidx], {});
    }
  }

  {
    // Test one feature in multiple sets
    int32_t constexpr kFeatures = 7;
    tree::TrainParam param = GetParameter();
    param.interaction_constraints = R"([[0, 1, 3], [3, 5, 6]])";
    FConstraintWrapper constraints;
    constraints.Reset(&ctx, param, kFeatures);
    std::vector<FConstraintWrapper::GroupId> h_sets{0, 0, 0, 1, 1, 1};
    std::vector<size_t> h_sets_ptr{0, 1, 2, 2, 4, 4, 5, 6};
    auto d_sets = constraints.GetDSets();
    ASSERT_EQ(h_sets.size(), d_sets.size());
    auto d_sets_ptr = constraints.GetSetsPtr();
    ASSERT_EQ(h_sets_ptr, std::vector<size_t>(d_sets_ptr.begin(), d_sets_ptr.end()));
    for (size_t i = 0; i < h_sets.size(); ++i) {
      ASSERT_EQ(h_sets[i], d_sets[i]);
    }
  }

  {
    // Test having more than 1 LBitField64::value_type
    int32_t constexpr kFeatures = 129;
    tree::TrainParam param = GetParameter();
    param.interaction_constraints = R"([[0, 1, 3], [3, 5, 128], [127, 128]])";
    FConstraintWrapper constraints;
    constraints.Reset(&ctx, param, kFeatures);
    auto d_sets = constraints.GetDSets();
    auto d_sets_ptr = constraints.GetSetsPtr();
    auto _128_beg = d_sets_ptr[128];
    auto _128_end = d_sets_ptr[128 + 1];
    ASSERT_EQ(_128_end - _128_beg, 2);
    ASSERT_EQ(d_sets[_128_beg], 1);
    ASSERT_EQ(d_sets[_128_end - 1], 2);
    constraints.Split(&ctx, -1, 0, 128);
    CompareBitField(constraints.FeatureMasks()[0], {3, 5, 127, 128});
    constraints.Reset(&ctx, param, kFeatures);
    CompareBitField(constraints.FeatureMasks()[0], {});
  }
}

TEST(GPUFeatureInteractionConstraint, ManyOverlappingGroups) {
  auto ctx = MakeCUDACtx(0);
  auto param = GetParameter();
  constexpr bst_feature_t kLast = 2049;
  std::set<uint32_t> expected{0, 1};
  std::string groups{"[[0,1]"};
  for (bst_feature_t fidx = 2; fidx <= kLast; ++fidx) {
    groups += ",[0," + std::to_string(fidx) + "]";
    expected.insert(fidx);
  }
  param.interaction_constraints = groups + "]";
  FConstraintWrapper constraints;
  constraints.Reset(&ctx, param, kLast + 1);
  constraints.Split(&ctx, -1, 0, 0);
  CompareBitField(constraints.FeatureMasks()[0], expected);
  constraints.Split(&ctx, 0, 1, kLast);
  CompareBitField(constraints.FeatureMasks()[1], {0, kLast});
  constraints.Split(&ctx, 1, 3, 0);
  CompareBitField(constraints.FeatureMasks()[3], {0, kLast});
}

TEST(GPUFeatureInteractionConstraint, Split) {
  auto ctx = MakeCUDACtx(0);
  tree::TrainParam param = GetParameter();
  int32_t constexpr kFeatures = 6;
  FConstraintWrapper constraints;
  constraints.Reset(&ctx, param, kFeatures);

  constraints.Split(&ctx, -1, 0, 1);
  CompareBitField(constraints.FeatureMasks()[0], {1, 2});
  constraints.Split(&ctx, 0, 1, 2);
  CompareBitField(constraints.FeatureMasks()[1], {1, 2});
}

namespace {
std::vector<bst_feature_t> AllowedFeatures(Context const* ctx,
                                           FeatureInteractionConstraintDevice* constraints,
                                           bst_node_t parent, bst_feature_t n_features) {
  auto masks = constraints->FeatureMasks();
  dh::device_vector<bst_feature_t> out(n_features);
  auto first = dh::make_counting_iterator<bst_feature_t>(0);
  auto end = thrust::copy_if(ctx->CUDACtx()->CTP(), first, first + n_features, out.begin(),
                             [=] __device__(bst_feature_t f) { return masks.Allows(parent, f); });
  std::vector<bst_feature_t> allowed(end - out.begin());
  thrust::copy(out.begin(), end, allowed.begin());
  return allowed;
}
}  // anonymous namespace

// Compare eligible features after each prescribed split. The sibling is queried again
// after its peer splits, since the two branches can retain different groups.
TEST(GPUFeatureInteractionConstraint, PathMatchesCPU) {
  auto ctx = MakeCUDACtx(0);
  bst_feature_t constexpr kFeatures = 5;
  FConstraintWrapper gpu;
  auto check_paths = [&](std::string const& groups, bst_feature_t root_feature,
                         bst_feature_t left_feature, bst_feature_t right_feature) {
    auto param = GetParameter();
    param.interaction_constraints = groups;
    FeatureInteractionConstraintHost cpu;
    cpu.Configure(param, kFeatures);
    gpu.Reset(&ctx, param, kFeatures);
    auto check = [&](bst_node_t nid, bst_node_t parent) {
      std::vector<bst_feature_t> expected;
      for (bst_feature_t f = 0; f < kFeatures; ++f) {
        if (cpu.Query(nid, f)) {
          expected.push_back(f);
        }
      }
      EXPECT_EQ(AllowedFeatures(&ctx, &gpu, parent, kFeatures), expected);
    };
    auto split = [&](bst_node_t parent, bst_node_t nid, bst_feature_t f, bst_node_t left,
                     bst_node_t right) {
      ASSERT_TRUE(cpu.Query(nid, f));
      cpu.Split(nid, f, left, right);
      gpu.Split(&ctx, parent, nid, f);
      check(left, nid);
      check(right, nid);
    };
    check(0, -1);
    split(-1, 0, root_feature, 1, 2);
    split(0, 1, left_feature, 3, 4);
    check(2, 0);
    split(0, 2, right_feature, 5, 6);
    check(3, 1);
  };

  check_paths("[[0,1],[1,3,4]]", 0, 1, 0);
  check_paths("[[0,1],[1,3,4]]", 1, 0, 4);
  check_paths("[[0,1],[0,2],[1,2]]", 0, 1, 2);
  check_paths("[[0,1]]", 4, 4, 4);
}

}  // namespace xgboost
