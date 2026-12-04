/**
 * Copyright 2018-2026 by Contributors
 */
#include <gtest/gtest.h>
#include <xgboost/base.h>                // for bst_node_t, bst_bin_t, Gradient...
#include <xgboost/context.h>             // for Context
#include <xgboost/data.h>                // for BatchIterator, BatchSet, DMatrix
#include <xgboost/host_device_vector.h>  // for HostDeviceVector
#include <xgboost/linalg.h>              // for MakeTensorView
#include <xgboost/logging.h>             // for Error, LogCheck_EQ, LogCheck_LT
#include <xgboost/span.h>                // for Span, operator!=
#include <xgboost/tree_model.h>          // for RegTree

#include <algorithm>  // for max, fill, shuffle
#include <cmath>      // for nextafter
#include <cstddef>    // for size_t
#include <cstdint>    // for int32_t, uint32_t
#include <iterator>   // for back_inserter
#include <limits>     // for numeric_limits
#include <memory>     // for shared_ptr, allocator, unique_ptr
#include <numeric>    // for iota, accumulate
#include <optional>   // for optional, nullopt
#include <random>     // for mt19937
#include <string>     // for to_string
#include <utility>    // for as_const
#include <vector>     // for vector

#include "../../../../src/collective/communicator-inl.h"  // for GetRank, GetWorldSize
#include "../../../../src/common/cache_manager.h"         // for CacheManager
#include "../../../../src/common/hist_util.h"             // for GHistRow, HistogramCuts, Sketch...
#include "../../../../src/common/ref_resource_view.h"     // for RefResourceView
#include "../../../../src/common/row_set.h"               // for RowSetCollection
#include "../../../../src/common/threading_utils.h"       // for BlockedSpace2d
#include "../../../../src/data/gradient_index.h"          // for GHistIndexMatrix
#include "../../../../src/tree/common_row_partitioner.h"  // for CommonRowPartitioner
#include "../../../../src/tree/driver.h"                  // for Driver
#include "../../../../src/tree/hist/expand_entry.h"       // for CPUExpandEntry
#include "../../../../src/tree/hist/hist_cache.h"         // for BoundedHistCollection
#include "../../../../src/tree/hist/hist_param.h"         // for HistMakerTrainParam
#include "../../../../src/tree/hist/histogram.h"          // for HistogramBuilder
#include "../../../../src/tree/tree_view.h"               // for ScalarTreeView
#include "../../categorical_helpers.h"                    // for OneHotEncodeFeature
#include "../../collective/test_worker.h"                 // for TestDistributedGlobal
#include "../../helpers.h"                                // for RandomDataGenerator, GenerateRa...

namespace xgboost::tree {
namespace {
void InitRowPartitionForTest(common::RowSetCollection *row_set, size_t n_samples,
                             size_t base_rowid = 0) {
  auto &row_indices = *row_set->Data();
  row_indices.resize(n_samples);
  std::iota(row_indices.begin(), row_indices.end(), base_rowid);
  row_set->Init();
}
}  // anonymous namespace

void TestAddHistRows(bool is_distributed) {
  Context ctx;
  std::vector<bst_node_t> nodes_to_build;
  std::vector<bst_node_t> nodes_to_sub;

  size_t constexpr kNRows = 8, kNCols = 16;
  int32_t constexpr kMaxBins = 4;
  auto p_fmat = RandomDataGenerator(kNRows, kNCols, 0.8).Seed(3).GenerateDMatrix();
  auto const &gmat =
      *(p_fmat->GetBatches<GHistIndexMatrix>(&ctx, BatchParam{kMaxBins, 0.5}).begin());

  RegTree tree;

  tree.Expand({SplitInfo{0, 0, 0, false}, {0, 0}, {0, 0}, {0, 0}, 0});
  tree.Expand({SplitInfo{tree[0].LeftChild(), 0, 0, false}, {0, 0}, {0, 0}, {0, 0}, 0});
  tree.Expand({SplitInfo{tree[0].RightChild(), 0, 0, false}, {0, 0}, {0, 0}, {0, 0}, 0});
  nodes_to_build.emplace_back(3);
  nodes_to_build.emplace_back(4);
  nodes_to_sub.emplace_back(5);
  nodes_to_sub.emplace_back(6);

  HistMakerTrainParam hist_param;
  HistogramBuilder histogram_builder;
  histogram_builder.Reset(&ctx, gmat.cut.TotalBins(), {kMaxBins, 0.5}, is_distributed, &hist_param);
  histogram_builder.AddHistRows(tree.HostScView(), &nodes_to_build, &nodes_to_sub, false);

  for (bst_node_t const &nidx : nodes_to_build) {
    ASSERT_TRUE(histogram_builder.Histogram().HistogramExists(nidx));
  }
  for (bst_node_t const &nidx : nodes_to_sub) {
    ASSERT_TRUE(histogram_builder.Histogram().HistogramExists(nidx));
  }
}

namespace {
void TestHistogramMinChildWeight(bool limit, bool is_distributed) {
  Context ctx;
  ctx.nthread = 2;
  auto dmat = GetDMatrixFromData({0.0f, 1.0f}, 2, 1);
  BatchParam batch{2, 0.5};
  auto const &gmat = *dmat->GetBatches<GHistIndexMatrix>(&ctx, batch).begin();
  TrainParam param;
  param.Init(Args{{"min_child_weight", "1"}});
  HistMakerTrainParam hist_param;
  if (limit) {
    hist_param.Init(Args{{"max_cached_hist_node", "1"}});
  }
  auto world = static_cast<float>(collective::GetWorldSize());
  for (float left_hess : {1.5f, std::nextafter(2.0f, 0.0f), 2.0f}) {
    for (float right_hess : {1.5f, std::nextafter(2.0f, 0.0f), 2.0f}) {
      SCOPED_TRACE(left_hess);
      SCOPED_TRACE(right_hess);
      RegTree tree;
      std::vector<CommonRowPartitioner> partitioners;
      partitioners.emplace_back(&ctx, 2, 0);
      std::vector<GradientPair> gpair{{-1.0f / world, left_hess / world},
                                      {1.0f / world, right_hess / world}};
      auto view = linalg::MakeTensorView(&ctx, common::Span<GradientPair const>{gpair}, 2, 1);
      MultiHistogramBuilder builder;
      builder.Reset(&ctx, gmat.cut.TotalBins(), 1, batch, is_distributed, &hist_param);
      CPUExpandEntry best{0, 0};
      builder.BuildRootHist(dmat.get(), tree.HostScView(), partitioners, view, best, batch);

      auto split_cond = gmat.cut.Values().front();
      GradientPairPrecise left{-1.0, left_hess}, right{1.0, right_hess};
      best.split.Update(1.0f, 0, split_cond, false, false, linalg::MakeVec(&left, 1),
                        linalg::MakeVec(&right, 1));
      tree.Expand({{0, 0, split_cond, false},
                   {0.0, left_hess + right_hess},
                   {0.0, left_hess},
                   {0.0, right_hess},
                   1.0});
      std::vector<CPUExpandEntry> candidates{best};
      partitioners.front().UpdatePosition(&ctx, gmat, candidates, tree.HostScView());
      Driver<CPUExpandEntry> driver{param};
      if (driver.IsChildValid(best, left_hess, right_hess)) {
        builder.BuildHistLeftRight(&ctx, dmat.get(), tree.HostScView(), partitioners, candidates,
                                   view, batch);
      }
      auto const &hist = builder.Histogram(0);
      bool can_split = left_hess >= 2.0f || right_hess >= 2.0f;
      EXPECT_EQ(hist.HistogramExists(1), can_split);
      EXPECT_EQ(hist.HistogramExists(2), can_split);
      if (!can_split) {
        // Skipping the entire batch must not allocate histograms or evict the parent.
        EXPECT_TRUE(hist.HistogramExists(0));
        continue;
      }
      EXPECT_EQ(hist.HistogramExists(0), !limit);
      // Even an unsplittable sibling is retained for subtraction if the other child
      // can split. With a full cache, both histograms are instead built directly.
      EXPECT_EQ(hist[1][0], GradientPairPrecise(-1.0, left_hess));
      EXPECT_EQ(hist[1][1], GradientPairPrecise());
      EXPECT_EQ(hist[2][0], GradientPairPrecise());
      EXPECT_EQ(hist[2][1], GradientPairPrecise(1.0, right_hess));
    }
  }
}
}  // namespace

TEST(CPUHistogram, MinChildWeight) {
  TestHistogramMinChildWeight(false, false);
  TestHistogramMinChildWeight(true, false);
}

TEST(CPUHistogram, DistributedMinChildWeight) {
  collective::TestDistributedGlobal(2, [] {
    TestHistogramMinChildWeight(false, true);
    TestHistogramMinChildWeight(true, true);
  });
}

TEST(CPUHistogram, CacheGrowth) {
  BoundedHistCollection cache;
  bst_bin_t constexpr kBins = 3;
  std::size_t constexpr kLimit = 7;
  cache.Reset(kBins, kLimit);
  std::size_t allocations = 0;
  for (bst_node_t n = 0; n < static_cast<bst_node_t>(kLimit); ++n) {
    auto previous_capacity = cache.Capacity();
    cache.AllocateHistograms(std::vector<bst_node_t>{n});
    allocations += cache.Capacity() != previous_capacity;
    ASSERT_EQ(cache.Size(), (n + 1) * kBins);
    ASSERT_GE(cache.Capacity(), cache.Size());
    ASSERT_LE(cache.Capacity(), kLimit * kBins);
    for (auto &bin : cache[n]) {
      bin = GradientPairPrecise{static_cast<double>(n), static_cast<double>(n + 1)};
    }
    // Growth must preserve every previously allocated histogram.
    for (bst_node_t old = 0; old <= n; ++old) {
      for (auto const &bin : cache[old]) {
        ASSERT_EQ(bin.GetGrad(), old);
        ASSERT_EQ(bin.GetHess(), old + 1);
      }
    }
  }
  ASSERT_EQ(allocations, 6);  // Bin capacities: 3, 6, 9, 13, 19, then the limit of 21.
  std::vector<bst_node_t> next{7};
  ASSERT_FALSE(cache.CanHost(next, {}));
  auto capacity = cache.Capacity();
  cache.Clear(true);
  ASSERT_TRUE(cache.HasExceeded());
  ASSERT_FALSE(cache.HistogramExists(0));
  cache.AllocateHistograms(next);
  ASSERT_EQ(cache.Size(), kBins);
  ASSERT_EQ(cache.Capacity(), capacity);

  // A batch may exceed the cache limit, but must not reserve additional spare capacity.
  cache.Reset(kBins, 2);
  std::vector<bst_node_t> batch(9);
  std::iota(batch.begin(), batch.end(), 0);
  ASSERT_FALSE(cache.CanHost(batch, {}));
  cache.AllocateHistograms(batch);
  ASSERT_EQ(cache.Size(), batch.size() * kBins);
  ASSERT_EQ(cache.Capacity(), cache.Size());
  ASSERT_FALSE(cache.HasExceeded());
  ASSERT_EQ(cache[8].size(), kBins);
}

TEST(CPUHistogram, AddRows) {
  TestAddHistRows(true);
  TestAddHistRows(false);
}

void TestSyncHist(bool is_distributed) {
  std::size_t constexpr kNRows = 8, kNCols = 16;
  bst_bin_t constexpr kMaxBins = 4;
  Context ctx;

  std::vector<bst_bin_t> nodes_for_explicit_hist_build;
  std::vector<bst_bin_t> nodes_for_subtraction_trick;
  RegTree tree;

  auto p_fmat = RandomDataGenerator(kNRows, kNCols, 0.8).Seed(3).GenerateDMatrix();
  auto const &gmat =
      *(p_fmat->GetBatches<GHistIndexMatrix>(&ctx, BatchParam{kMaxBins, 0.5}).begin());

  HistogramBuilder histogram;
  uint32_t total_bins = gmat.cut.Ptrs().back();
  HistMakerTrainParam hist_param;
  histogram.Reset(&ctx, total_bins, {kMaxBins, 0.5}, is_distributed, &hist_param);

  common::RowSetCollection row_set_collection;
  {
    row_set_collection.Clear();
    std::vector<bst_idx_t> &row_indices = *row_set_collection.Data();
    row_indices.resize(kNRows);
    std::iota(row_indices.begin(), row_indices.end(), 0);
    row_set_collection.Init();
  }

  // level 0
  nodes_for_explicit_hist_build.emplace_back(0);
  histogram.AddHistRows(tree.HostScView(), &nodes_for_explicit_hist_build,
                        &nodes_for_subtraction_trick, false);

  tree.Expand({SplitInfo{0, 0, 0, false}, {0, 0}, {0, 0}, {0, 0}, 0});
  nodes_for_explicit_hist_build.clear();
  nodes_for_subtraction_trick.clear();

  // level 1
  nodes_for_explicit_hist_build.emplace_back(tree[0].LeftChild());
  nodes_for_subtraction_trick.emplace_back(tree[0].RightChild());

  histogram.AddHistRows(tree.HostScView(), &nodes_for_explicit_hist_build,
                        &nodes_for_subtraction_trick, false);

  tree.Expand({SplitInfo{tree[0].LeftChild(), 0, 0, false}, {0, 0}, {0, 0}, {0, 0}, 0});
  tree.Expand({SplitInfo{tree[0].RightChild(), 0, 0, false}, {0, 0}, {0, 0}, {0, 0}, 0});

  nodes_for_explicit_hist_build.clear();
  nodes_for_subtraction_trick.clear();
  // level 2
  nodes_for_explicit_hist_build.emplace_back(3);
  nodes_for_subtraction_trick.emplace_back(4);
  nodes_for_explicit_hist_build.emplace_back(5);
  nodes_for_subtraction_trick.emplace_back(6);

  histogram.AddHistRows(tree.HostScView(), &nodes_for_explicit_hist_build,
                        &nodes_for_subtraction_trick, false);

  const size_t n_nodes = nodes_for_explicit_hist_build.size();
  ASSERT_EQ(n_nodes, 2ul);
  row_set_collection.AddSplit(0, tree[0].LeftChild(), tree[0].RightChild(), 4, 4);
  row_set_collection.AddSplit(1, tree[1].LeftChild(), tree[1].RightChild(), 2, 2);
  row_set_collection.AddSplit(2, tree[2].LeftChild(), tree[2].RightChild(), 2, 2);

  common::BlockedSpace2d space(
      n_nodes,
      [&](std::size_t nidx_in_set) {
        bst_node_t nidx = nodes_for_explicit_hist_build[nidx_in_set];
        return row_set_collection[nidx].Size();
      },
      256);

  std::vector<common::GHistRow> target_hists(n_nodes);
  for (size_t i = 0; i < nodes_for_explicit_hist_build.size(); ++i) {
    bst_node_t nidx = nodes_for_explicit_hist_build[i];
    target_hists[i] = histogram.Histogram()[nidx];
  }

  // set values to specific nodes hist
  std::vector<size_t> n_ids = {1, 2};
  for (size_t i : n_ids) {
    auto this_hist = histogram.Histogram()[i];
    double *p_hist = reinterpret_cast<double *>(this_hist.data());
    for (size_t bin_id = 0; bin_id < 2 * total_bins; ++bin_id) {
      p_hist[bin_id] = 2 * bin_id;
    }
  }
  n_ids[0] = 3;
  n_ids[1] = 5;
  for (size_t i : n_ids) {
    auto this_hist = histogram.Histogram()[i];
    double *p_hist = reinterpret_cast<double *>(this_hist.data());
    for (size_t bin_id = 0; bin_id < 2 * total_bins; ++bin_id) {
      p_hist[bin_id] = bin_id;
    }
  }

  histogram.Buffer().Reset(1, n_nodes, space, target_hists);
  // sync hist
  histogram.SyncHistogram(&ctx, tree.HostScView(), nodes_for_explicit_hist_build,
                          nodes_for_subtraction_trick);

  using GHistRowT = common::GHistRow;
  auto check_hist = [](const GHistRowT parent, const GHistRowT left, const GHistRowT right,
                       size_t begin, size_t end) {
    const double *p_parent = reinterpret_cast<const double *>(parent.data());
    const double *p_left = reinterpret_cast<const double *>(left.data());
    const double *p_right = reinterpret_cast<const double *>(right.data());
    for (size_t i = 2 * begin; i < 2 * end; ++i) {
      ASSERT_EQ(p_parent[i], p_left[i] + p_right[i]);
    }
  };
  size_t node_id = 0;
  for (auto const &nidx : nodes_for_explicit_hist_build) {
    auto this_hist = histogram.Histogram()[nidx];
    const size_t parent_id = tree[nidx].Parent();
    const size_t subtraction_node_id = nodes_for_subtraction_trick[node_id];
    auto parent_hist = histogram.Histogram()[parent_id];
    auto sibling_hist = histogram.Histogram()[subtraction_node_id];

    check_hist(parent_hist, this_hist, sibling_hist, 0, total_bins);
    ++node_id;
  }
  node_id = 0;
  for (auto const &nidx : nodes_for_subtraction_trick) {
    auto this_hist = histogram.Histogram()[nidx];
    const size_t parent_id = tree[nidx].Parent();
    const size_t subtraction_node_id = nodes_for_explicit_hist_build[node_id];
    auto parent_hist = histogram.Histogram()[parent_id];
    auto sibling_hist = histogram.Histogram()[subtraction_node_id];

    check_hist(parent_hist, this_hist, sibling_hist, 0, total_bins);
    ++node_id;
  }
}

TEST(CPUHistogram, SyncHist) {
  TestSyncHist(true);
  TestSyncHist(false);
}

void TestBuildHistogram(Context const *ctx, bool is_distributed, bool force_read_by_column) {
  size_t constexpr kNRows = 8, kNCols = 16;
  int32_t constexpr kMaxBins = 4;
  auto p_fmat = RandomDataGenerator(kNRows, kNCols, 0.8).Seed(3).GenerateDMatrix();
  auto const &gmat =
      *(p_fmat->GetBatches<GHistIndexMatrix>(ctx, BatchParam{kMaxBins, 0.5}).begin());
  uint32_t total_bins = gmat.cut.Ptrs().back();

  static double constexpr kEps = 1e-6;
  std::vector<GradientPair> gpair = {{0.23f, 0.24f}, {0.24f, 0.25f}, {0.26f, 0.27f},
                                     {0.27f, 0.28f}, {0.27f, 0.29f}, {0.37f, 0.39f},
                                     {0.47f, 0.49f}, {0.57f, 0.59f}};

  bst_node_t nid = 0;
  HistogramBuilder histogram;
  HistMakerTrainParam hist_param;
  histogram.Reset(ctx, total_bins, {kMaxBins, 0.5}, is_distributed, &hist_param);

  RegTree tree;

  common::RowSetCollection row_set_collection;
  row_set_collection.Clear();
  std::vector<bst_idx_t> &row_indices = *row_set_collection.Data();
  row_indices.resize(kNRows);
  std::iota(row_indices.begin(), row_indices.end(), 0);
  row_set_collection.Init();

  CPUExpandEntry node{RegTree::kRoot, tree.GetDepth(0)};
  std::vector<bst_node_t> nodes_to_build{node.nid};
  std::vector<bst_node_t> dummy_sub;

  histogram.AddHistRows(tree.HostScView(), &nodes_to_build, &dummy_sub, false);
  common::BlockedSpace2d space{
      1, [&](std::size_t nidx_in_set) { return row_set_collection[nidx_in_set].Size(); }, 256};
  for (auto const &gidx : p_fmat->GetBatches<GHistIndexMatrix>(ctx, {kMaxBins, 0.5})) {
    histogram.BuildHist(0, space, gidx, row_set_collection, nodes_to_build,
                        linalg::MakeTensorView(ctx, gpair, gpair.size()), force_read_by_column);
  }
  histogram.SyncHistogram(ctx, tree.HostScView(), nodes_to_build, {});

  // Check if number of histogram bins is correct
  ASSERT_EQ(histogram.Histogram()[nid].size(), gmat.cut.Ptrs().back());
  std::vector<GradientPairPrecise> histogram_expected(histogram.Histogram()[nid].size());

  // Compute the correct histogram (histogram_expected)
  CHECK_EQ(gpair.size(), kNRows);
  for (size_t rid = 0; rid < kNRows; ++rid) {
    const size_t ibegin = gmat.row_ptr[rid];
    const size_t iend = gmat.row_ptr[rid + 1];
    for (size_t i = ibegin; i < iend; ++i) {
      const size_t bin_id = gmat.index[i];
      histogram_expected[bin_id] += GradientPairPrecise(gpair[rid]);
    }
  }

  // Now validate the computed histogram returned by BuildHist
  for (size_t i = 0; i < histogram.Histogram()[nid].size(); ++i) {
    GradientPairPrecise sol = histogram_expected[i];
    ASSERT_NEAR(sol.GetGrad(), histogram.Histogram()[nid][i].GetGrad(), kEps);
    ASSERT_NEAR(sol.GetHess(), histogram.Histogram()[nid][i].GetHess(), kEps);
  }
}

TEST(CPUHistogram, BuildHist) {
  Context ctx;
  TestBuildHistogram(&ctx, true, false);
  TestBuildHistogram(&ctx, false, false);
  TestBuildHistogram(&ctx, true, true);
  TestBuildHistogram(&ctx, false, true);
}

namespace {
template <typename GradientSumT>
void ValidateCategoricalHistogram(size_t n_categories, common::Span<GradientSumT> onehot,
                                  common::Span<GradientSumT> cat) {
  auto cat_sum = std::accumulate(cat.cbegin(), cat.cend(), GradientPairPrecise{});
  for (size_t c = 0; c < n_categories; ++c) {
    auto zero = onehot[c * 2];
    auto one = onehot[c * 2 + 1];

    auto chosen = cat[c];
    auto not_chosen = cat_sum - chosen;

    ASSERT_LE(RelError(zero.GetGrad(), not_chosen.GetGrad()), kRtEps);
    ASSERT_LE(RelError(zero.GetHess(), not_chosen.GetHess()), kRtEps);

    ASSERT_LE(RelError(one.GetGrad(), chosen.GetGrad()), kRtEps);
    ASSERT_LE(RelError(one.GetHess(), chosen.GetHess()), kRtEps);
  }
}

void TestHistogramCategorical(size_t n_categories, bool force_read_by_column) {
  size_t constexpr kRows = 340;
  bst_bin_t constexpr kBins = 256;
  auto x = GenerateRandomCategoricalSingleColumn(kRows, n_categories);
  auto cat_m = GetDMatrixFromData(x, kRows, 1);
  cat_m->Info().feature_types.HostVector().push_back(FeatureType::kCategorical);
  Context ctx;

  BatchParam batch_param{0, kBins};

  RegTree tree;
  CPUExpandEntry node{RegTree::kRoot, tree.GetDepth(RegTree::kRoot)};
  std::vector<bst_node_t> nodes_to_build;
  nodes_to_build.push_back(node.nid);

  auto gpair = GenerateRandomGradients(kRows, 0, 2);

  common::RowSetCollection row_set_collection;
  row_set_collection.Clear();
  std::vector<bst_idx_t> &row_indices = *row_set_collection.Data();
  row_indices.resize(kRows);
  std::iota(row_indices.begin(), row_indices.end(), 0);
  row_set_collection.Init();
  HistMakerTrainParam hist_param;
  std::vector<bst_node_t> dummy_sub;

  common::BlockedSpace2d space{
      1, [&](std::size_t nidx_in_set) { return row_set_collection[nidx_in_set].Size(); }, 256};

  /**
   * Generate hist with cat data.
   */
  HistogramBuilder cat_hist;
  for (auto const &gidx : cat_m->GetBatches<GHistIndexMatrix>(&ctx, {kBins, 0.5})) {
    auto total_bins = gidx.cut.TotalBins();
    cat_hist.Reset(&ctx, total_bins, {kBins, 0.5}, false, &hist_param);
    cat_hist.AddHistRows(tree.HostScView(), &nodes_to_build, &dummy_sub, false);
    cat_hist.BuildHist(0, space, gidx, row_set_collection, nodes_to_build,
                       linalg::MakeTensorView(&ctx, gpair.ConstHostSpan(), gpair.Size()),
                       force_read_by_column);
  }
  cat_hist.SyncHistogram(&ctx, tree.HostScView(), nodes_to_build, {});

  /**
   * Generate hist with one hot encoded data.
   */
  auto x_encoded = OneHotEncodeFeature(x, n_categories);
  auto encode_m = GetDMatrixFromData(x_encoded, kRows, n_categories);
  HistogramBuilder onehot_hist;
  for (auto const &gidx : encode_m->GetBatches<GHistIndexMatrix>(&ctx, {kBins, 0.5})) {
    auto total_bins = gidx.cut.TotalBins();
    onehot_hist.Reset(&ctx, total_bins, {kBins, 0.5}, false, &hist_param);
    onehot_hist.AddHistRows(tree.HostScView(), &nodes_to_build, &dummy_sub, false);
    onehot_hist.BuildHist(0, space, gidx, row_set_collection, nodes_to_build,
                          linalg::MakeTensorView(&ctx, gpair.ConstHostSpan(), gpair.Size()),
                          force_read_by_column);
  }
  onehot_hist.SyncHistogram(&ctx, tree.HostScView(), nodes_to_build, {});

  auto cat = cat_hist.Histogram()[0];
  auto onehot = onehot_hist.Histogram()[0];
  ValidateCategoricalHistogram(n_categories, onehot, cat);
}
}  // anonymous namespace

TEST(CPUHistogram, Categorical) {
  for (size_t n_categories = 2; n_categories < 8; ++n_categories) {
    TestHistogramCategorical(n_categories, false);
  }
  for (size_t n_categories = 2; n_categories < 8; ++n_categories) {
    TestHistogramCategorical(n_categories, true);
  }
}
namespace {
void TestHistogramExternalMemory(Context const *ctx, BatchParam batch_param, bool is_approx,
                                 bool force_read_by_column) {
  size_t constexpr kEntries = 1 << 16;
  auto m =
      RandomDataGenerator{kEntries / 8, 8, 0.0f}.Batches(4).GenerateSparsePageDMatrix("temp", true);

  std::vector<float> hess(m->Info().num_row_, 1.0);
  if (is_approx) {
    batch_param.hess = hess;
  }

  std::vector<bst_idx_t> partition_size(1, 0);
  bst_bin_t total_bins{0};
  bst_idx_t n_samples{0};

  auto gpair = GenerateRandomGradients(m->Info().num_row_, 0.0, 1.0);
  auto const &h_gpair = gpair.HostVector();

  RegTree tree;
  std::vector<bst_node_t> nodes{RegTree::kRoot};
  common::BlockedSpace2d space{
      1, [&](std::size_t nidx_in_set) { return partition_size.at(nidx_in_set); }, 256};

  common::GHistRow multi_page;
  HistogramBuilder multi_build;
  HistMakerTrainParam hist_param;
  std::vector<bst_node_t> dummy_sub;
  {
    /**
     * Multi page
     */
    std::vector<common::RowSetCollection> rows_set;
    for (auto const &page : m->GetBatches<GHistIndexMatrix>(ctx, batch_param)) {
      CHECK_LT(page.base_rowid, m->Info().num_row_);
      auto n_rows_in_node = page.Size();
      partition_size[0] = std::max(partition_size[0], n_rows_in_node);
      total_bins = page.cut.TotalBins();
      n_samples += n_rows_in_node;

      rows_set.emplace_back();
      InitRowPartitionForTest(&rows_set.back(), n_rows_in_node, page.base_rowid);
    }
    ASSERT_EQ(n_samples, m->Info().num_row_);

    multi_build.Reset(ctx, total_bins, batch_param, false, &hist_param);
    multi_build.AddHistRows(tree.HostScView(), &nodes, &dummy_sub, false);
    std::size_t page_idx{0};
    for (auto const &page : m->GetBatches<GHistIndexMatrix>(ctx, batch_param)) {
      multi_build.BuildHist(page_idx, space, page, rows_set[page_idx], nodes,
                            linalg::MakeTensorView(ctx, h_gpair, h_gpair.size()),
                            force_read_by_column);
      ++page_idx;
    }
    multi_build.SyncHistogram(ctx, tree.HostScView(), nodes, {});

    multi_page = multi_build.Histogram()[RegTree::kRoot];
  }

  HistogramBuilder single_build;
  common::GHistRow single_page;
  {
    /**
     * Single page
     */
    common::RowSetCollection row_set_collection;
    InitRowPartitionForTest(&row_set_collection, n_samples);

    single_build.Reset(ctx, total_bins, batch_param, false, &hist_param);
    SparsePage concat;
    std::vector<float> hess(m->Info().num_row_, 1.0f);
    for (auto const &page : m->GetBatches<SparsePage>()) {
      concat.Push(page);
    }

    auto cut = common::SketchOnDMatrix(ctx, m.get(), batch_param.max_bin, false, hess);
    GHistIndexMatrix gmat(ctx, concat, {}, cut, batch_param.max_bin, false,
                          std::numeric_limits<double>::quiet_NaN());

    single_build.AddHistRows(tree.HostScView(), &nodes, &dummy_sub, false);
    single_build.BuildHist(0, space, gmat, row_set_collection, nodes,
                           linalg::MakeTensorView(ctx, h_gpair, h_gpair.size()),
                           force_read_by_column);
    single_build.SyncHistogram(ctx, tree.HostScView(), nodes, {});

    single_page = single_build.Histogram()[RegTree::kRoot];
  }

  for (size_t i = 0; i < single_page.size(); ++i) {
    ASSERT_NEAR(single_page[i].GetGrad(), multi_page[i].GetGrad(), kRtEps);
    ASSERT_NEAR(single_page[i].GetHess(), multi_page[i].GetHess(), kRtEps);
  }
}
}  // anonymous namespace

TEST(CPUHistogram, ExternalMemory) {
  int32_t constexpr kBins = 256;
  Context ctx;

  TestHistogramExternalMemory(&ctx, BatchParam{kBins, common::Span<float>{}, false}, true, false);
  TestHistogramExternalMemory(&ctx, BatchParam{kBins, common::Span<float>{}, false}, true, true);

  float sparse_thresh{0.5};
  TestHistogramExternalMemory(&ctx, {kBins, sparse_thresh}, false, false);
  TestHistogramExternalMemory(&ctx, {kBins, sparse_thresh}, false, true);
  sparse_thresh = std::numeric_limits<float>::quiet_NaN();
  TestHistogramExternalMemory(&ctx, {kBins, sparse_thresh}, false, false);
  TestHistogramExternalMemory(&ctx, {kBins, sparse_thresh}, false, true);
}

namespace {
using NodeHists = std::vector<std::vector<GradientPairPrecise>>;

// Copy rows [begin, end) of `src` into a page; drop some entries to make it sparse.
SparsePage SlicePage(HostSparsePageView const &src, bst_idx_t begin, bst_idx_t end, bool sparse) {
  SparsePage page;
  auto &offset = page.offset.HostVector();
  auto &data = page.data.HostVector();
  for (auto i = begin; i < end; ++i) {
    auto row = src[i];
    for (std::size_t j = 0; j < row.size(); ++j) {
      if (!sparse || j % 3 != 1) {
        data.push_back(row[j]);
      }
    }
    offset.push_back(data.size());
  }
  page.SetBaseRowId(begin);
  return page;
}

// Sum the gradients of each node's rows into its bins, one row at a time.
NodeHists NaiveHist(std::vector<std::unique_ptr<GHistIndexMatrix>> const &pages,
                    std::vector<common::RowSetCollection> const &rows,
                    std::vector<bst_node_t> const &nodes, std::vector<GradientPair> const &gpair) {
  NodeHists out(nodes.size(), std::vector<GradientPairPrecise>(pages.front()->cut.TotalBins()));
  for (std::size_t p = 0; p < pages.size(); ++p) {
    auto const &page = *pages[p];
    for (std::size_t k = 0; k < nodes.size(); ++k) {
      for (auto ridx : rows[p][nodes[k]]) {
        auto r = ridx - page.base_rowid;
        for (auto i = page.row_ptr[r]; i < page.row_ptr[r + 1]; ++i) {
          out[k][page.index[i]] += GradientPairPrecise{gpair[ridx]};
        }
      }
    }
  }
  return out;
}

NodeHists BuildNodeHists(Context const *ctx, std::optional<bool> by_feature,
                         std::vector<std::unique_ptr<GHistIndexMatrix>> const &pages,
                         std::vector<common::RowSetCollection> const &rows,
                         std::vector<bst_node_t> const &nodes,
                         std::vector<GradientPair> const &gpair, bool is_distributed = false) {
  HistogramBuilder builder;
  HistMakerTrainParam hist_param;
  builder.Reset(ctx, pages.front()->cut.TotalBins(), BatchParam{}, is_distributed, &hist_param);
  builder.ForceFeatureRanges(by_feature);
  RegTree tree;
  auto nodes_to_build = nodes;
  std::vector<bst_node_t> nodes_to_sub;
  builder.AddHistRows(tree.HostScView(), &nodes_to_build, &nodes_to_sub, false);
  // Stale values that the build must overwrite.
  for (auto nidx : nodes) {
    auto hist = builder.Histogram()[nidx];
    std::fill(hist.begin(), hist.end(), GradientPairPrecise{1e3, 1e3});
  }

  std::vector<std::size_t> max_rows(nodes.size(), 0);
  for (auto const &page_rows : rows) {
    for (std::size_t k = 0; k < nodes.size(); ++k) {
      max_rows[k] = std::max(max_rows[k], page_rows[nodes[k]].Size());
    }
  }
  // Small row blocks, so that the row mode uses several threads per node.
  common::BlockedSpace2d space{nodes.size(), [&](std::size_t k) { return max_rows[k]; }, 8};
  for (std::size_t p = 0; p < pages.size(); ++p) {
    builder.BuildHist(p, space, *pages[p], rows[p], nodes,
                      linalg::MakeTensorView(ctx, gpair, gpair.size()), false);
  }
  builder.SyncHistogram(ctx, tree.HostScView(), nodes, {});

  NodeHists out;
  for (auto nidx : nodes) {
    auto hist = builder.Histogram()[nidx];
    out.emplace_back(hist.cbegin(), hist.cend());
  }
  return out;
}

void CheckNodeHists(NodeHists const &expected, NodeHists const &actual) {
  ASSERT_EQ(expected.size(), actual.size());
  for (std::size_t k = 0; k < expected.size(); ++k) {
    ASSERT_EQ(expected[k].size(), actual[k].size());
    for (std::size_t i = 0; i < expected[k].size(); ++i) {
      ASSERT_NEAR(expected[k][i].GetGrad(), actual[k][i].GetGrad(), 1e-6) << k << " " << i;
      ASSERT_NEAR(expected[k][i].GetHess(), actual[k][i].GetHess(), 1e-6) << k << " " << i;
    }
  }
}

// One page per element of `dense_pages`; a sparse page drops a third of its entries.
void TestFeatureRanges(bst_bin_t max_bin, std::vector<bool> const &dense_pages) {
  bst_idx_t constexpr kRowsPerPage = 700;
  bst_feature_t constexpr kCols = 8;
  bst_idx_t const n_rows = kRowsPerPage * dense_pages.size();
  Context ctx;
  ctx.Init(Args{{"nthread", "16"}});

  auto p_fmat = RandomDataGenerator{n_rows, kCols, 0.0}.Seed(5).GenerateDMatrix();
  auto cuts = common::SketchOnDMatrix(&ctx, p_fmat.get(), max_bin);
  auto const &src = *p_fmat->GetBatches<SparsePage>().begin();
  auto src_view = src.GetView();

  std::vector<std::unique_ptr<GHistIndexMatrix>> pages;
  std::vector<common::RowSetCollection> rows(dense_pages.size());
  std::mt19937 rng{3};
  for (std::size_t p = 0; p < dense_pages.size(); ++p) {
    auto begin = p * kRowsPerPage;
    auto page = SlicePage(src_view, begin, begin + kRowsPerPage, !dense_pages[p]);
    pages.emplace_back(std::make_unique<GHistIndexMatrix>(
        &ctx, page, common::Span<FeatureType const>{}, cuts, max_bin, dense_pages[p],
        std::numeric_limits<double>::quiet_NaN()));
    ASSERT_EQ(pages.back()->IsDense(), dense_pages[p]);
    if (dense_pages[p]) {
      ASSERT_EQ(pages.back()->index.GetBinTypeSize(),
                max_bin > 256 ? common::kUint16BinsTypeSize : common::kUint8BinsTypeSize);
    }

    // Node 3 has a few rows (none on page 1), node 4 many, node 5 none.
    auto &page_rows = rows[p];
    auto &ridx = *page_rows.Data();
    ridx.resize(kRowsPerPage);
    std::iota(ridx.begin(), ridx.end(), begin);
    std::shuffle(ridx.begin(), ridx.end(), rng);
    page_rows.Init();
    bst_idx_t n_left = kRowsPerPage / 2, n_small = p == 1 ? 0 : 5;
    page_rows.AddSplit(0, 1, 2, n_left, kRowsPerPage - n_left);
    page_rows.AddSplit(1, 3, 4, n_small, n_left - n_small);
    page_rows.AddSplit(2, 5, 6, 0, kRowsPerPage - n_left);
  }
  std::vector<bst_node_t> nodes{3, 4, 5, 6};

  auto h_gpair = GenerateRandomGradients(n_rows, -1.0f, 1.0f).HostVector();

  // Partial ranges of `BuildHist` add up to the full build and leave the other bins alone.
  for (std::size_t p = 0; p < pages.size(); ++p) {
    auto const &page = *pages[p];
    auto const &cut_ptrs = page.cut.Ptrs();
    auto const &page_rows = *rows[p].Data();
    std::vector<GradientPairPrecise> full(page.cut.TotalBins());
    for (auto ridx : page_rows) {
      auto r = ridx - page.base_rowid;
      for (auto i = page.row_ptr[r]; i < page.row_ptr[r + 1]; ++i) {
        full[page.index[i]] += GradientPairPrecise{h_gpair[ridx]};
      }
    }
    for (auto range :
         {common::FeatureRange{0, 3}, common::FeatureRange{3, 5}, common::FeatureRange{5, kCols}}) {
      std::vector<GradientPairPrecise> part(full.size());
      common::GHistRow hist{part.data(), part.size()};
      common::Span<bst_idx_t const> span_rows{page_rows};
      common::Span<GradientPair const> span_gpair{h_gpair};
      if (page.IsDense()) {
        common::BuildHist<false>(span_gpair, span_rows, page, hist, false, 1, range);
      } else {
        common::BuildHist<true>(span_gpair, span_rows, page, hist, false, 1, range);
      }
      for (std::size_t i = 0; i < full.size(); ++i) {
        bool in_range = i >= cut_ptrs[range.begin] && i < cut_ptrs[range.end];
        auto expected = in_range ? full[i] : GradientPairPrecise{};
        ASSERT_NEAR(expected.GetGrad(), part[i].GetGrad(), 1e-6) << p << " " << i;
        ASSERT_NEAR(expected.GetHess(), part[i].GetHess(), 1e-6) << p << " " << i;
      }
    }
  }

  auto expected = NaiveHist(pages, rows, nodes, h_gpair);
  for (auto by_feature :
       {std::optional<bool>{true}, std::optional<bool>{false}, std::optional<bool>{std::nullopt}}) {
    CheckNodeHists(expected, BuildNodeHists(&ctx, by_feature, pages, rows, nodes, h_gpair));
  }
  // Allreduce of one worker.
  CheckNodeHists(expected, BuildNodeHists(&ctx, true, pages, rows, nodes, h_gpair, true));
  Context ctx1;
  ctx1.Init(Args{{"nthread", "1"}});
  CheckNodeHists(expected, BuildNodeHists(&ctx1, true, pages, rows, nodes, h_gpair));
}
}  // anonymous namespace

TEST(CPUHistogram, FeatureRanges) {
  for (bst_bin_t max_bin : {16, 512}) {
    TestFeatureRanges(max_bin, {true});
    TestFeatureRanges(max_bin, {false});
    TestFeatureRanges(max_bin, {true, true, true});
    // The mode is chosen on the first page and kept for the others.
    TestFeatureRanges(max_bin, {true, false, true});
    TestFeatureRanges(max_bin, {false, true});
  }
}

TEST(CPUHistogram, UseFeatureRanges) {
  bst_feature_t constexpr kCols = 8;
  bst_bin_t constexpr kBins = 16;
  Context ctx;
  ctx.Init(Args{{"nthread", "16"}});
  if (ctx.Threads() < 2) {
    GTEST_SKIP() << "Needs more than one thread.";
  }
  HistMakerTrainParam hist_param;
  std::size_t constexpr kL2 = 1 << 20;
  auto use_feature_ranges = [&](Context const *ctx, bst_idx_t n_rows, float sparsity,
                                bst_feature_t n_cols = kCols, std::size_t l2_size = kL2) {
    auto p_fmat = RandomDataGenerator{n_rows, n_cols, sparsity}.GenerateDMatrix();
    auto const &gidx = *p_fmat->GetBatches<GHistIndexMatrix>(ctx, BatchParam{kBins, 0.5}).begin();
    common::BlockedSpace2d space{1, [&](std::size_t) { return n_rows; }, 256};
    HistogramBuilder builder;
    builder.Reset(ctx, gidx.cut.TotalBins(), BatchParam{kBins, 0.5}, false, &hist_param);
    return builder.UseFeatureRanges(space, gidx, 1, l2_size);
  };
  // A node within one row block would use one thread.
  ASSERT_TRUE(use_feature_ranges(&ctx, 16, 0.0));
  // A node with a block per thread already uses every thread.
  ASSERT_FALSE(use_feature_ranges(&ctx, 4096, 0.0));
  ASSERT_FALSE(use_feature_ranges(&ctx, 16, 0.3));
  ASSERT_FALSE(use_feature_ranges(&ctx, 16, 0.0, 1));
  // The rows of the node (8 bin indices, a gradient and a row index each) must fit in L2.
  std::size_t constexpr kRowBytes = kCols + sizeof(GradientPair) + sizeof(bst_idx_t);
  ASSERT_TRUE(use_feature_ranges(&ctx, 16, 0.0, kCols, 16 * kRowBytes));
  ASSERT_FALSE(use_feature_ranges(&ctx, 16, 0.0, kCols, 16 * kRowBytes - 1));
  Context ctx1;
  ctx1.Init(Args{{"nthread", "1"}});
  ASSERT_FALSE(use_feature_ranges(&ctx1, 16, 0.0));
}

TEST(CPUHistogram, DistributedFeatureRanges) {
  collective::TestDistributedGlobal(2, [] {
    bst_idx_t constexpr kRows = 600;
    bst_feature_t constexpr kCols = 8;
    bst_bin_t constexpr kBins = 16;
    Context ctx;
    ctx.Init(Args{{"nthread", "4"}});
    auto p_fmat = RandomDataGenerator{kRows, kCols, 0.0}.Seed(5).GenerateDMatrix();
    auto cuts = common::SketchOnDMatrix(&ctx, p_fmat.get(), kBins);
    auto const &src = *p_fmat->GetBatches<SparsePage>().begin();
    std::vector<std::unique_ptr<GHistIndexMatrix>> pages;
    pages.emplace_back(std::make_unique<GHistIndexMatrix>(
        &ctx, SlicePage(src.GetView(), 0, kRows, false), common::Span<FeatureType const>{}, cuts,
        kBins, true, std::numeric_limits<double>::quiet_NaN()));

    // Each worker holds every other row.
    auto worker_rows = [&](std::int32_t rank) {
      std::vector<common::RowSetCollection> rows(1);
      auto &ridx = *rows.front().Data();
      for (bst_idx_t i = rank; i < kRows; i += 2) {
        ridx.push_back(i);
      }
      rows.front().Init();
      bst_idx_t n_left = ridx.size() / 3;
      rows.front().AddSplit(0, 1, 2, n_left, ridx.size() - n_left);
      return rows;
    };
    std::vector<bst_node_t> nodes{1, 2};
    auto h_gpair = GenerateRandomGradients(kRows, -1.0f, 1.0f).HostVector();
    auto expected = NaiveHist(pages, worker_rows(0), nodes, h_gpair);
    auto other = NaiveHist(pages, worker_rows(1), nodes, h_gpair);
    for (std::size_t k = 0; k < expected.size(); ++k) {
      for (std::size_t i = 0; i < expected[k].size(); ++i) {
        expected[k][i] += other[k][i];
      }
    }
    // The workers build in different modes before the allreduce.
    auto rank = collective::GetRank();
    auto rows = worker_rows(rank);
    CheckNodeHists(expected, BuildNodeHists(&ctx, rank == 0, pages, rows, nodes, h_gpair, true));
    CheckNodeHists(expected, BuildNodeHists(&ctx, rank != 0, pages, rows, nodes, h_gpair, true));
  });
}

TEST(CPUHistogram, FeatureRangesMultiTarget) {
  bst_idx_t constexpr kRows = 64;
  bst_feature_t constexpr kCols = 10;
  bst_target_t constexpr kTargets = 2;
  bst_bin_t constexpr kBins = 16;
  for (std::int32_t n_threads : {1, 16}) {
    Context ctx;
    ctx.Init(Args{{"nthread", std::to_string(n_threads)}});
    auto p_fmat = RandomDataGenerator{kRows, kCols, 0.0}.Seed(7).GenerateDMatrix();
    BatchParam batch{kBins, TrainParam::DftSparseThreshold()};
    auto const &gidx = *p_fmat->GetBatches<GHistIndexMatrix>(&ctx, batch).begin();
    ASSERT_TRUE(gidx.IsDense());
    auto h_gpair = GenerateRandomGradients(kRows * kTargets, -1.0f, 1.0f).HostVector();
    // Column-major, as the updater passes it.
    linalg::Matrix<GradientPair> gpair_mat{
        {kRows, static_cast<bst_idx_t>(kTargets)}, ctx.Device(), linalg::Order::kF};
    auto h_gpair_mat = gpair_mat.HostView();
    for (bst_idx_t r = 0; r < kRows; ++r) {
      for (bst_target_t t = 0; t < kTargets; ++t) {
        h_gpair_mat(r, t) = h_gpair[r * kTargets + t];
      }
    }
    auto gpair = std::as_const(gpair_mat).HostView();

    RegTree tree;
    MultiHistogramBuilder builder;
    HistMakerTrainParam hist_param;
    builder.Reset(&ctx, gidx.cut.TotalBins(), kTargets, batch, false, &hist_param);
    std::vector<CommonRowPartitioner> partitioners;
    partitioners.emplace_back(&ctx, kRows, /*base_rowid=*/0);

    CPUExpandEntry best;
    if (ctx.Threads() > 1) {
      // Small enough to be built by feature range.
      HistogramBuilder single;
      single.Reset(&ctx, gidx.cut.TotalBins(), batch, false, &hist_param);
      auto space = ConstructHistSpace(partitioners, {best.nid}, gidx,
                                      common::CacheManager{}.L1Size(), kBins, false);
      ASSERT_TRUE(single.UseFeatureRanges(space, gidx, 1, common::CacheManager{}.L2Size()));
    }

    auto check = [&](bst_node_t nidx) {
      for (bst_target_t t = 0; t < kTargets; ++t) {
        std::vector<GradientPairPrecise> expected(gidx.cut.TotalBins());
        for (auto ridx : partitioners.front()[nidx]) {
          for (auto i = gidx.row_ptr[ridx]; i < gidx.row_ptr[ridx + 1]; ++i) {
            expected[gidx.index[i]] += GradientPairPrecise{h_gpair[ridx * kTargets + t]};
          }
        }
        auto hist = builder.Histogram(t)[nidx];
        CheckNodeHists({expected}, {std::vector<GradientPairPrecise>(hist.cbegin(), hist.cend())});
      }
    };

    builder.BuildRootHist(p_fmat.get(), tree.HostScView(), partitioners, gpair, best, batch);
    check(best.nid);

    auto split_cond = gidx.cut.Values()[gidx.cut.Ptrs()[1] + kBins / 2];
    GradientPairPrecise sum{1.0, 1.0};
    best.split.Update(1.0f, 1, split_cond, false, false, linalg::MakeVec(&sum, 1),
                      linalg::MakeVec(&sum, 1));
    tree.Expand({{best.nid, best.split.SplitIndex(), best.split.split_value, false},
                 {2.0f, 2.0f},
                 {1.0f, best.split.left_sum[0].GetHess()},
                 {1.0f, best.split.right_sum[0].GetHess()},
                 best.GetLossChange()});
    std::vector<CPUExpandEntry> valid_candidates{best};
    partitioners.front().UpdatePosition(&ctx, gidx, valid_candidates, tree.HostScView());
    builder.BuildHistLeftRight(&ctx, p_fmat.get(), tree.HostScView(), partitioners,
                               valid_candidates, gpair, batch);
    check(tree.LeftChild(best.nid));
    check(tree.RightChild(best.nid));
  }
}

namespace {
class OverflowTest : public ::testing::TestWithParam<bool> {
 public:
  std::vector<GradientPairPrecise> TestOverflow(bool limit, bool is_distributed) {
    bst_bin_t constexpr kBins = 256;
    Context ctx;
    HistMakerTrainParam hist_param;
    if (limit) {
      hist_param.Init(Args{{"max_cached_hist_node", "1"}});
    }

    auto Xy = RandomDataGenerator{8192, 16, 0.5}.Bins(kBins).GenerateQuantileDMatrix(true);

    double sparse_thresh{TrainParam::DftSparseThreshold()};
    auto batch = BatchParam{kBins, sparse_thresh};
    bst_bin_t n_total_bins{0};
    float split_cond{0};
    for (auto const &page : Xy->GetBatches<GHistIndexMatrix>(&ctx, batch)) {
      n_total_bins = page.cut.TotalBins();
      // use a cut point in the second column for split
      split_cond = page.cut.Values()[kBins + kBins / 2];
    }

    RegTree tree;
    MultiHistogramBuilder hist_builder;

    hist_builder.Reset(&ctx, n_total_bins, tree.NumTargets(), batch, is_distributed, &hist_param);

    std::vector<CommonRowPartitioner> partitioners;
    partitioners.emplace_back(&ctx, Xy->Info().num_row_, /*base_rowid=*/0);

    auto gpair = GenerateRandomGradients(Xy->Info().num_row_, 0.0, 1.0);

    CPUExpandEntry best;
    hist_builder.BuildRootHist(Xy.get(), tree.HostScView(), partitioners,
                               linalg::MakeTensorView(&ctx, gpair.ConstHostSpan(), gpair.Size(), 1),
                               best, batch);

    GradientPairPrecise sum{1.0, 1.0};
    best.split.Update(1.0f, 1, split_cond, false, false, linalg::MakeVec(&sum, 1),
                      linalg::MakeVec(&sum, 1));
    tree.Expand({{best.nid, best.split.SplitIndex(), best.split.split_value, false},
                 {2.0f, 2.0f},
                 {1.0f, best.split.left_sum[0].GetHess()},
                 {1.0f, best.split.right_sum[0].GetHess()},
                 best.GetLossChange()});

    std::vector<CPUExpandEntry> valid_candidates{best};
    for (auto const &page : Xy->GetBatches<GHistIndexMatrix>(&ctx, batch)) {
      partitioners.front().UpdatePosition(&ctx, page, valid_candidates, tree.HostScView());
    }
    CHECK_NE(partitioners.front()[tree.LeftChild(best.nid)].Size(), 0);
    CHECK_NE(partitioners.front()[tree.RightChild(best.nid)].Size(), 0);

    hist_builder.BuildHistLeftRight(
        &ctx, Xy.get(), tree.HostScView(), partitioners, valid_candidates,
        linalg::MakeTensorView(&ctx, gpair.ConstHostSpan(), gpair.Size(), 1), batch);

    if (limit) {
      CHECK(!hist_builder.Histogram(0).HistogramExists(best.nid));
    } else {
      CHECK(hist_builder.Histogram(0).HistogramExists(best.nid));
    }

    std::vector<GradientPairPrecise> result;
    auto hist = hist_builder.Histogram(0)[tree.LeftChild(best.nid)];
    std::copy(hist.cbegin(), hist.cend(), std::back_inserter(result));
    hist = hist_builder.Histogram(0)[tree.RightChild(best.nid)];
    std::copy(hist.cbegin(), hist.cend(), std::back_inserter(result));

    return result;
  }

  void RunTest() {
    auto param = GetParam();
    auto res0 = this->TestOverflow(false, param);
    auto res1 = this->TestOverflow(true, param);
    ASSERT_EQ(res0, res1);
  }
};

auto MakeParamsForTest() { return std::vector<bool>{true, false}; }
}  // anonymous namespace

TEST_P(OverflowTest, Overflow) { this->RunTest(); }

INSTANTIATE_TEST_SUITE_P(CPUHistogram, OverflowTest, ::testing::ValuesIn(MakeParamsForTest()));
}  // namespace xgboost::tree
