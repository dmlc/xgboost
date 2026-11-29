/**
 * Copyright 2019-2025, XGBoost Contributors
 */
#include "gbtree_model.h"

#include <algorithm>  // for transform, max_element
#include <cstddef>    // for size_t
#include <numeric>    // for partial_sum
#include <utility>    // for move, pair

#include "../common/threading_utils.h"  // for ParallelFor
#include "xgboost/context.h"            // for Context
#include "xgboost/json.h"               // for Json, get, Integer, Array, FromJson, ToJson, Json...
#include "xgboost/learner.h"            // for LearnerModelState
#include "xgboost/logging.h"            // for LogCheck_EQ, CHECK_EQ, CHECK
#include "xgboost/tree_model.h"         // for RegTree

namespace xgboost::gbm {
namespace {
// For creating the tree indptr from old models.
void MakeIndptr(GBTreeModel* out_model) {
  auto const& tree_info = out_model->tree_info.ConstHostVector();
  if (tree_info.empty()) {
    return;
  }

  auto n_groups = *std::max_element(tree_info.cbegin(), tree_info.cend()) + 1;

  auto& indptr = out_model->iteration_indptr;
  auto layer_trees = out_model->param.num_parallel_tree * n_groups;
  CHECK_NE(layer_trees, 0);
  indptr.resize(out_model->param.num_trees / layer_trees + 1, 0);
  indptr[0] = 0;

  for (std::size_t i = 1; i < indptr.size(); ++i) {
    indptr[i] = n_groups * out_model->param.num_parallel_tree;
  }
  std::partial_sum(indptr.cbegin(), indptr.cend(), indptr.begin());
}

// Validate the consistency of the model.
void Validate(GBTreeModel const& model) {
  CHECK_EQ(model.trees.size(), model.param.num_trees);
  CHECK_EQ(model.tree_info.Size(), model.param.num_trees);
  // True even if the model is empty since we should always have 0 as the first element.
  CHECK_EQ(model.iteration_indptr.back(), model.param.num_trees);
  CHECK_LE(model.weight_drop.size(), model.trees.size());
}
}  // namespace

void GBTreeModel::SaveModel(Json* p_out) const {
  auto& out = *p_out;
  CHECK_EQ(param.num_trees, static_cast<int>(trees.size()));
  CHECK_LE(weight_drop.size(), trees.size());
  out["gbtree_model_param"] = ToJson(param);
  std::vector<Json> trees_json(trees.size());

  common::ParallelFor(trees.size(), ctx_->Threads(), [&](auto t) {
    auto const& tree = trees[t];
    Json jtree{Object{}};
    tree->SaveModel(&jtree);
    jtree["id"] = Integer{static_cast<Integer::Int>(t)};
    trees_json[t] = std::move(jtree);
  });

  auto const& h_tree_info = tree_info.ConstHostVector();
  std::vector<Json> tree_info_json(tree_info.Size());
  for (size_t i = 0; i < h_tree_info.size(); ++i) {
    tree_info_json[i] = Integer(h_tree_info[i]);
  }

  out["trees"] = Array(std::move(trees_json));
  out["tree_info"] = Array(std::move(tree_info_json));

  std::vector<Json> jiteration_indptr(iteration_indptr.size());
  std::transform(iteration_indptr.cbegin(), iteration_indptr.cend(), jiteration_indptr.begin(),
                 [](bst_tree_t i) { return Integer{i}; });
  out["iteration_indptr"] = Array{std::move(jiteration_indptr)};

  if (!weight_drop.empty()) {
    std::vector<Json> j_weight_drop(weight_drop.size());
    std::transform(weight_drop.cbegin(), weight_drop.cend(), j_weight_drop.begin(),
                   [](bst_float weight) { return Number{weight}; });
    out["weight_drop"] = Array{std::move(j_weight_drop)};
  }

  this->Cats()->Save(&out["cats"]);
}

void GBTreeModel::LoadModel(Json const& in) {
  FromJson(in["gbtree_model_param"], &param);

  trees.clear();
  trees_to_update.clear();

  auto const& jmodel = get<Object const>(in);

  auto const& trees_json = get<Array const>(jmodel.at("trees"));
  CHECK_EQ(trees_json.size(), param.num_trees);
  trees.resize(param.num_trees);

  auto const& tree_info_json = get<Array const>(jmodel.at("tree_info"));
  CHECK_EQ(tree_info_json.size(), param.num_trees);
  auto& h_tree_info = this->tree_info.HostVector();
  h_tree_info.resize(param.num_trees);

  common::ParallelFor(param.num_trees, ctx_->Threads(), [&](auto t) {
    auto tree_id = get<Integer const>(trees_json[t]["id"]);
    CHECK_EQ(tree_id, t);
    trees.at(tree_id).reset(new RegTree{});
    trees[tree_id]->LoadModel(trees_json[t]);
  });

  auto const n_groups = learner_model_state->num_output_group;
  for (bst_tree_t i = 0; i < param.num_trees; ++i) {
    auto const group_idx = get<Integer const>(tree_info_json[i]);
    CHECK(group_idx >= 0 && group_idx < n_groups);
    h_tree_info[i] = static_cast<bst_target_t>(group_idx);
  }

  auto indptr_it = jmodel.find("iteration_indptr");
  iteration_indptr.clear();
  if (indptr_it != jmodel.cend()) {
    auto const& vec = get<Array const>(indptr_it->second);
    iteration_indptr.resize(vec.size());
    std::transform(vec.cbegin(), vec.cend(), iteration_indptr.begin(),
                   [](Json const& v) { return get<Integer const>(v); });
  } else {
    MakeIndptr(this);
  }

  weight_drop.clear();
  auto weight_it = jmodel.find("weight_drop");
  if (weight_it != jmodel.cend()) {
    auto const& j_weight_drop = get<Array const>(weight_it->second);
    weight_drop.resize(j_weight_drop.size());
    std::transform(j_weight_drop.cbegin(), j_weight_drop.cend(), weight_drop.begin(),
                   [](Json const& weight) { return get<Number const>(weight); });
  }

  auto p_cats = std::make_shared<CatContainer>();
  auto cat_it = jmodel.find("cats");
  if (cat_it != jmodel.cend()) {
    p_cats->Load(cat_it->second);
  }
  this->cats_ = std::move(p_cats);
  Validate(*this);
}

bst_tree_t GBTreeModel::CommitModel(TreesOneIter&& new_trees) {
  CHECK(!iteration_indptr.empty());
  CHECK_EQ(iteration_indptr.back(), param.num_trees);
  bst_tree_t n_new_trees{0};

  if (learner_model_state->IsVectorLeaf()) {
    n_new_trees += new_trees.front().size();
    this->CommitModelGroup(std::move(new_trees.front()), 0);
  } else {
    for (bst_target_t gidx{0}; gidx < learner_model_state->OutputLength(); ++gidx) {
      n_new_trees += new_trees[gidx].size();
      this->CommitModelGroup(std::move(new_trees[gidx]), gidx);
    }
  }

  iteration_indptr.push_back(n_new_trees + iteration_indptr.back());
  Validate(*this);
  return n_new_trees;
}

void GBTreeModel::CommitModelGroup(TreesOneGroup&& new_trees, bst_target_t group_idx) {
  auto& h_tree_info = this->tree_info.HostVector();
  for (auto& new_tree : new_trees) {
    trees.push_back(std::move(new_tree));
    h_tree_info.push_back(group_idx);
  }
  param.num_trees += static_cast<int>(new_trees.size());
}

common::Span<bst_target_t const> GBTreeModel::TreeGroups(DeviceOrd device) const {
  return device.IsCPU() ? this->tree_info.ConstHostSpan()
                        : (this->tree_info.SetDevice(device), this->tree_info.ConstDeviceSpan());
}
}  // namespace xgboost::gbm
