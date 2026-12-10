/**
 * Copyright 2020-2026, XGBoost Contributors
 */
#include <gtest/gtest.h>
#include <xgboost/context.h>  // for Context

#include <algorithm>  // for shuffle, none_of, transform, fill
#include <cstdint>    // for int64_t, uint32_t, uint64_t
#include <limits>     // for numeric_limits
#include <memory>     // for unique_ptr
#include <numeric>    // for iota, accumulate
#include <random>     // for mt19937
#include <sstream>    // for stringstream
#include <tuple>      // for tuple
#include <vector>     // for vector

#include "../../../../src/common/cuda_rt_utils.h"          // for GetMpCnt
#include "../../../../src/data/device_adapter.cuh"         // for CupyAdapter, GetRowCounts
#include "../../../../src/tree/gpu_hist/expand_entry.cuh"  // for GPUExpandEntry
#include "../../../../src/tree/gpu_hist/histogram.cuh"
#include "../../../../src/tree/gpu_hist/row_partitioner.cuh"  // for RowPartitioner
#include "../../../../src/tree/hist/hist_param.h"             // for HistMakerTrainParam
#include "../../../../src/tree/param.h"                       // for TrainParam
#include "../../categorical_helpers.h"                        // for OneHotEncodeFeature
#include "../../helpers.h"
#include "dummy_quantizer.cuh"

namespace xgboost::tree {
TEST(Histogram, HistShmemBytes) {
  auto device = 0;
  auto optin = dh::MaxSharedMemoryOptin(device);
  auto budget = HistShmemBytes(device);
  ASSERT_GT(budget, 0);
  ASSERT_LE(budget, optin);
}

// Check how the flush budget and wave targets determine entries per sub-segment.
TEST(Histogram, ChooseSubsegmentSize) {
  using cuda_impl::SliceSegment;
  std::size_t constexpr kEntries = 1 << 22, kEntriesPerTile = 1024, kResidentBlocks = 32;
  bst_target_t constexpr kTargets = 1;
  std::uint32_t constexpr kBits = 8;
  // These inputs give bounds of 4096 and 32768 entries per sub-segment.
  // No flush: minimum entries per sub-segment.
  ASSERT_EQ(SliceSegment(kEntries, kEntriesPerTile, kResidentBlocks, kTargets,
                         /*hist_bytes_per_block=*/0, kBits),
            4096);
  // Moderate histogram: the flush budget selects an intermediate sub-segment size.
  ASSERT_EQ(SliceSegment(kEntries, kEntriesPerTile, kResidentBlocks, kTargets,
                         /*hist_bytes_per_block=*/2048, kBits),
            8192);
  // Large histogram: the maximum entries per sub-segment takes priority over the flush budget.
  ASSERT_EQ(SliceSegment(kEntries, kEntriesPerTile, kResidentBlocks, kTargets,
                         /*hist_bytes_per_block=*/16384, kBits),
            32768);
}

TEST(Histogram, CacheLimit) {
  HistMakerTrainParam param;
  param.Init(Args{});
  auto device = DeviceOrd::CUDA(0);
  EXPECT_EQ(param.MaxCachedHistNodes(device, 1024), 4096);
  EXPECT_EQ(param.MaxCachedHistNodes(device, 1 << 19), 256);
  EXPECT_EQ(param.MaxCachedHistNodes(device, 1 << 20), 128);
  EXPECT_EQ(param.MaxCachedHistNodes(device, 1 << 28), 1);
  EXPECT_EQ(param.MaxCachedHistNodes(DeviceOrd::CPU(), 1 << 20), 65536);

  param.UpdateAllowUnknown(Args{{"max_cached_hist_node", "300"}});
  EXPECT_EQ(param.MaxCachedHistNodes(device, 1 << 20), 300);
}

TEST(Histogram, BatchCrossesCacheLimit) {
  auto ctx = MakeCUDACtx(0);
  DeviceHistogramStorage histogram;
  // Release the initial reserve so this small test exercises capacity growth.
  histogram.Data().shrink_to_fit();
  histogram.Reset(128, 5);
  histogram.AllocateHistograms(&ctx, {0});
  histogram.AllocateHistograms(&ctx, {1, 2});
  histogram.AllocateHistograms(&ctx, {3, 4});
  ASSERT_EQ(histogram.Data().capacity(), 5 * histogram.HistogramSize());

  histogram.Reset(128, 4);
  histogram.AllocateHistograms(&ctx, {0, 1, 2});
  histogram.AllocateHistograms(&ctx, {3, 4});
  ASSERT_EQ(histogram.GetNodeHistogram(3).data() + 128, histogram.GetNodeHistogram(4).data());
  histogram.AllocateHistograms(&ctx, {5, 6});
  ASSERT_TRUE(histogram.HistogramExists(2));
  ASSERT_FALSE(histogram.HistogramExists(3));
}

TEST(Histogram, OverflowCapacity) {
  auto ctx = MakeCUDACtx(0);
  DeviceHistogramStorage histogram;
  histogram.Reset(128, 2);
  histogram.AllocateHistograms(&ctx, {0});
  histogram.AllocateHistograms(&ctx, {1, 2});
  histogram.AllocateHistograms(&ctx, {3, 4, 5});
  ASSERT_EQ(histogram.OverflowCapacity(), 3 * histogram.HistogramSize());
  // Node 6 fits in the remaining cache slot, so node 7 can reuse its parent's overflow slot.
  auto* parent = histogram.GetNodeHistogram(3).data();
  std::vector<GPUExpandEntry> candidates{{3}};
  std::vector<bst_node_t> siblings{7};
  histogram.AllocateChildren(&ctx, candidates, {6}, siblings);
  ASSERT_FALSE(histogram.ReuseParent(3, 7).empty());
  ASSERT_EQ(histogram.GetNodeHistogram(7).data(), parent);
  ASSERT_FALSE(histogram.HistogramExists(3));

  histogram.AllocateHistograms(&ctx, {8, 9});
  ASSERT_EQ(histogram.OverflowCapacity(), 3 * histogram.HistogramSize());
  ASSERT_FALSE(histogram.HistogramExists(7));
  ASSERT_TRUE(histogram.HistogramExists(6));
  ASSERT_TRUE(histogram.HistogramExists(0));
}

TEST(Histogram, DeviceHistogramStorage) {
  // Ensures that node allocates correctly after reaching `kStopGrowingSize`.
  auto ctx = MakeCUDACtx(0);
  constexpr size_t kNBins = 128;
  constexpr int kNNodes = 4;
  constexpr size_t kStopGrowing = kNNodes * kNBins * 2u;
  DeviceHistogramStorage histogram{};
  histogram.Reset(kNBins, kNNodes);
  for (int i = 0; i < kNNodes; ++i) {
    histogram.AllocateHistograms(&ctx, {i});
  }
  ASSERT_EQ(histogram.Data().size(), kStopGrowing);
  histogram.Reset(kNBins, kNNodes);

  // Use allocated memory but do not erase nidx_map.
  for (int i = 0; i < kNNodes; ++i) {
    histogram.AllocateHistograms(&ctx, {i});
  }
  for (int i = 0; i < kNNodes; ++i) {
    ASSERT_TRUE(histogram.HistogramExists(i));
  }

  // Add two new nodes
  histogram.AllocateHistograms(&ctx, {kNNodes});
  histogram.AllocateHistograms(&ctx, {kNNodes + 1});

  // Old cached nodes should still exist
  for (int i = 0; i < kNNodes; ++i) {
    ASSERT_TRUE(histogram.HistogramExists(i));
  }

  // Should be deleted
  ASSERT_FALSE(histogram.HistogramExists(kNNodes));
  // Most recent node should exist
  ASSERT_TRUE(histogram.HistogramExists(kNNodes + 1));

  // Add same node again - should fail
  EXPECT_ANY_THROW(histogram.AllocateHistograms(&ctx, {kNNodes + 1}););
}

TEST(Histogram, SubtractionTrick) {
  auto ctx = MakeCUDACtx(0);
  bst_bin_t n_bins = 16;

  DeviceHistogramBuilder histogram;
  // One persistent slot is passed from the root to the child obtained by subtraction.
  histogram.Reset(&ctx, /*max_cached_hist_nodes=*/1, n_bins, false);
  histogram.AllocateHistograms(&ctx, {0});
  auto* root_hist = histogram.GetNodeHistogram(0).data();
  std::vector<GPUExpandEntry> root{{0}};
  std::vector<bst_node_t> build{1}, siblings{2};
  histogram.AllocateChildren(&ctx, root, build, siblings);

  auto fill = [&](bst_node_t nidx, GradientPairInt64 v) {
    auto hist = histogram.GetNodeHistogram(nidx);
    thrust::fill(ctx.CUDACtx()->CTP(), dh::tbegin(hist), dh::tend(hist), v);
  };
  fill(0, GradientPairInt64{10, 20});
  fill(1, GradientPairInt64{3, 4});

  auto need_build = histogram.SubtractHist(&ctx, root, build, siblings);
  ASSERT_TRUE(need_build.empty());
  ASSERT_EQ(histogram.GetNodeHistogram(2).data(), root_hist);
  std::vector<GradientPairInt64> h_hist(n_bins);
  dh::CopyDeviceSpanToVector(&h_hist, histogram.GetNodeHistogram(2));
  for (auto v : h_hist) {
    ASSERT_EQ(v, (GradientPairInt64{7, 16}));
  }

  // Node 1 is lost when overflow is reused, but node 2 still occupies the root's slot.
  std::vector<GPUExpandEntry> candidates{{1}, {2}};
  build = {3, 5};
  siblings = {4, 6};
  histogram.AllocateChildren(&ctx, candidates, build, siblings);
  ASSERT_EQ(histogram.GetNodeHistogram(3).data() + n_bins, histogram.GetNodeHistogram(5).data());
  need_build = histogram.SubtractHist(&ctx, candidates, build, siblings);
  ASSERT_EQ(need_build, (std::vector<bst_node_t>{4}));
  ASSERT_EQ(histogram.GetNodeHistogram(6).data(), root_hist);
  dh::CopyDeviceSpanToVector(&h_hist, histogram.GetNodeHistogram(4));
  for (auto v : h_hist) {
    ASSERT_EQ(v, GradientPairInt64{});
  }
}

TEST(Histogram, ZeroOnAllocate) {
  // The storage is reused across trees without being cleared on reset.
  auto ctx = MakeCUDACtx(0);
  bst_bin_t n_bins = 16;
  DeviceHistogramBuilder histogram;
  auto fill = [&](bst_node_t nidx) {
    auto hist = histogram.GetNodeHistogram(nidx);
    thrust::fill(ctx.CUDACtx()->CTP(), dh::tbegin(hist), dh::tend(hist), GradientPairInt64{1, 1});
  };
  auto expect_zero = [&](bst_node_t nidx) {
    std::vector<GradientPairInt64> h_hist(n_bins);
    dh::CopyDeviceSpanToVector(&h_hist, histogram.GetNodeHistogram(nidx));
    for (auto v : h_hist) {
      ASSERT_EQ(v, GradientPairInt64{});
    }
  };

  histogram.Reset(&ctx, /*max_cached_hist_nodes=*/8, n_bins, false);
  histogram.AllocateHistograms(&ctx, {0});
  histogram.AllocateHistograms(&ctx, {1, 2});
  for (bst_node_t nidx : {0, 1, 2}) {
    fill(nidx);
  }

  // The next tree uses the same memory.
  histogram.Reset(&ctx, /*max_cached_hist_nodes=*/8, n_bins, false);
  histogram.AllocateHistograms(&ctx, {0});
  expect_zero(0);
  histogram.AllocateHistograms(&ctx, {1, 2});
  expect_zero(1);
  expect_zero(2);
}

TEST(Histogram, SubtractionTrickBatch) {
  auto ctx = MakeCUDACtx(0);
  bst_bin_t n_bins = 37;

  DeviceHistogramBuilder histogram;
  histogram.Reset(&ctx, /*max_cached_hist_nodes=*/16, n_bins, false);
  histogram.AllocateHistograms(&ctx, {1, 2});
  // The parent of nodes 8 and 7 has no histogram, node 7 must be built.
  std::vector<GPUExpandEntry> candidates{{1}, {2}, {9}};
  std::vector<bst_node_t> build{3, 5, 8}, siblings{4, 6, 7};
  histogram.AllocateChildren(&ctx, candidates, build, siblings);

  // Distinct values for every node and bin.
  auto value = [](bst_node_t nidx, bst_bin_t i) {
    return GradientPairInt64{nidx * 1000 + i, -(nidx * 100 + i)};
  };
  auto fill = [&](bst_node_t nidx) {
    std::vector<GradientPairInt64> h_hist(n_bins);
    for (bst_bin_t i = 0; i < n_bins; ++i) {
      h_hist[i] = value(nidx, i);
    }
    auto hist = histogram.GetNodeHistogram(nidx);
    thrust::copy(h_hist.cbegin(), h_hist.cend(), dh::tbegin(hist));
  };
  for (bst_node_t nidx : {1, 2, 3, 5, 8}) {
    fill(nidx);
  }

  auto need_build = histogram.SubtractHist(&ctx, candidates, build, siblings);
  ASSERT_EQ(need_build, (std::vector<bst_node_t>{7}));

  auto check = [&](bst_node_t parent, bst_node_t built, bst_node_t subtracted) {
    std::vector<GradientPairInt64> h_hist(n_bins);
    dh::CopyDeviceSpanToVector(&h_hist, histogram.GetNodeHistogram(subtracted));
    for (bst_bin_t i = 0; i < n_bins; ++i) {
      ASSERT_EQ(h_hist[i], value(parent, i) - value(built, i));
    }
  };
  check(1, 3, 4);
  check(2, 5, 6);
}

void ValidateCategoricalHistogram(size_t n_categories, common::Span<GradientPairInt64> onehot,
                                  common::Span<GradientPairInt64> cat) {
  auto cat_sum = std::accumulate(cat.cbegin(), cat.cend(), GradientPairInt64{});
  for (size_t c = 0; c < n_categories; ++c) {
    auto zero = onehot[c * 2];
    auto one = onehot[c * 2 + 1];

    auto chosen = cat[c];
    auto not_chosen = cat_sum - chosen;
    ASSERT_EQ(zero, not_chosen);
    ASSERT_EQ(one, chosen);
  }
}

// Test 1 vs rest categorical histogram is equivalent to one hot encoded data.
void TestGPUHistogramCategorical(size_t num_categories) {
  auto ctx = MakeCUDACtx(0);
  size_t kRows = std::max(static_cast<decltype(num_categories)>(340), num_categories);
  size_t constexpr kBins = 256;
  auto x = GenerateRandomCategoricalSingleColumn(kRows, num_categories);
  auto cat_m = GetDMatrixFromData(x, kRows, 1);
  cat_m->Info().feature_types.HostVector().push_back(FeatureType::kCategorical);
  auto batch_param = BatchParam{kBins, tree::TrainParam::DftSparseThreshold()};
  tree::RowPartitioner row_partitioner;
  row_partitioner.Reset(&ctx, kRows, 0);
  auto ridx = row_partitioner.GetRows(0);
  dh::device_vector<GradientPairInt64> cat_hist(num_categories);

  auto gpairs_i64 = GenerateGradientsFixedPoint(&ctx, kRows, 1, 0.0f, 2.0f).gpair;
  /**
   * Generate hist with cat data.
   */
  for (auto const& batch : cat_m->GetBatches<EllpackPage>(&ctx, batch_param)) {
    auto* page = batch.Impl();
    FeatureGroups single_group(page->Cuts());
    DeviceHistogramBuilder builder;
    builder.Reset(&ctx, HistMakerTrainParam::CudaDefaultNodes(num_categories), num_categories,
                  false);
    page->Visit(&ctx, {}, [&](auto&& acc) {
      builder.BuildHistogram(&ctx, acc, single_group, gpairs_i64.View(ctx.Device()).Values(), ridx,
                             dh::ToSpan(cat_hist));
    });
  }

  /**
   * Generate hist with one hot encoded data.
   */
  auto x_encoded = OneHotEncodeFeature(x, num_categories);
  auto encode_m = GetDMatrixFromData(x_encoded, kRows, num_categories);
  dh::device_vector<GradientPairInt64> encode_hist(2 * num_categories);
  for (auto const& batch : encode_m->GetBatches<EllpackPage>(&ctx, batch_param)) {
    auto* page = batch.Impl();
    FeatureGroups single_group(page->Cuts());
    DeviceHistogramBuilder builder;
    builder.Reset(&ctx, HistMakerTrainParam::CudaDefaultNodes(encode_hist.size()),
                  encode_hist.size(), false);
    page->Visit(&ctx, {}, [&](auto&& acc) {
      builder.BuildHistogram(&ctx, acc, single_group, gpairs_i64.View(ctx.Device()).Values(), ridx,
                             dh::ToSpan(encode_hist));
    });
  }

  std::vector<GradientPairInt64> h_cat_hist(cat_hist.size());
  thrust::copy(cat_hist.begin(), cat_hist.end(), h_cat_hist.begin());

  std::vector<GradientPairInt64> h_encode_hist(encode_hist.size());
  thrust::copy(encode_hist.begin(), encode_hist.end(), h_encode_hist.begin());
  ValidateCategoricalHistogram(num_categories, common::Span<GradientPairInt64>{h_encode_hist},
                               common::Span<GradientPairInt64>{h_cat_hist});
}

TEST(Histogram, GPUHistCategorical) {
  for (size_t num_categories : {2, 7}) {
    TestGPUHistogramCategorical(num_categories);
  }
  // Larger than the shared memory size, must use global memory since there's no feature
  // group with a single feature. The one-hot matrix is `n_categories` squared, so exceed the
  // budget by the smallest margin that still forces the global path.
  auto max_shmem = dh::MaxSharedMemoryOptin(0);
  auto n_categories = common::DivRoundUp(max_shmem, sizeof(GradientPairInt64)) + 1;
  TestGPUHistogramCategorical(n_categories);
}

namespace {
void TestAtomicAdd(char const* name, std::vector<std::int64_t> const& h_inputs) {
  SCOPED_TRACE(name);
  auto expected = static_cast<std::uint64_t>(
      std::accumulate(h_inputs.cbegin(), h_inputs.cend(), std::int64_t{0}));
  dh::device_vector<std::int64_t> inputs(h_inputs);
  // Keep low/high words separate, as in the production SoA layout.
  dh::device_vector<std::uint32_t> result(3, 0);
  auto d_inputs = inputs.data().get();
  auto d_result = result.data().get();
  dh::LaunchN(inputs.size(), [=] __device__(std::size_t i) {
    AtomicAdd64As32(d_result, d_result + 2, d_inputs[i]);
  });
  EXPECT_EQ(result[0], static_cast<std::uint32_t>(expected));
  EXPECT_EQ(result[2], static_cast<std::uint32_t>(expected >> 32));
  EXPECT_EQ(result[1], 0u);
}
}  // namespace

TEST(Histogram, AtomicAddInt64) {
  std::size_t constexpr kElements = 1024;
  std::vector<std::int64_t> inputs(kElements);
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    auto value = static_cast<std::int64_t>(i);
    inputs[i] = i % 2 == 0 ? value : -value;
  }
  TestAtomicAdd("mixed signs", inputs);

  // Positive and negative sums that don't fit in 32 bits.
  std::fill(inputs.begin(), inputs.end(), std::numeric_limits<std::uint32_t>::max() / 2);
  TestAtomicAdd("positive overflow", inputs);
  std::fill(inputs.begin(), inputs.end(), std::numeric_limits<std::int32_t>::min() / 2);
  TestAtomicAdd("negative overflow", inputs);
}

TEST(Histogram, Quantiser) {
  auto ctx = MakeCUDACtx(0);
  std::size_t n_samples{16};
  HostDeviceVector<GradientPair> gpair(n_samples, GradientPair{1.0, 1.0});
  gpair.SetDevice(ctx.Device());

  GradientQuantiserGroup quantiser_group{&ctx,
                                         linalg::MakeVec(ctx.Device(), gpair.ConstDeviceSpan())};
  auto quantiser = quantiser_group[0];
  for (auto v : gpair.ConstHostVector()) {
    auto gh = quantiser.ToFloatingPoint(quantiser.ToFixedPoint(v));
    ASSERT_EQ(gh.GetGrad(), 1.0);
    ASSERT_EQ(gh.GetHess(), 1.0);
  }

  GradientQuantiser hess_floor_quantiser{GradientPairPrecise{1.0, 10.0},
                                         GradientPairPrecise{1.0, 0.1}};
  auto tiny_hess = hess_floor_quantiser.ToFixedPoint(GradientPairPrecise{0.25, 0.05});
  ASSERT_EQ(tiny_hess.GetQuantisedGrad(), 0);
  ASSERT_EQ(tiny_hess.GetQuantisedHess(), 1);

  auto zero_hess = hess_floor_quantiser.ToFixedPoint(GradientPairPrecise{0.25, 0.0});
  ASSERT_EQ(zero_hess.GetQuantisedHess(), 0);

  auto tiny_hess_float = hess_floor_quantiser.ToFixedPoint(GradientPair{0.25f, 0.05f});
  ASSERT_EQ(tiny_hess_float.GetQuantisedGrad(), 0);
  ASSERT_EQ(tiny_hess_float.GetQuantisedHess(), 1);
}
namespace {
enum CacheMode {
  kNoCache = 0,
  kCopy = 1,
  kDirect = 2,
};
constexpr char const* kCacheNames[] = {"nocache", "copy", "direct"};

// The histogram of several pages must match the histogram of the pages concatenated.
//
// `force_global` selects the accumulation path inside the kernel, which is orthogonal to
// page iteration and the host cache.
class HistogramExternalMemoryTest : public ::testing::TestWithParam<std::tuple<float, CacheMode>> {
 public:
  void Run(float sparsity, CacheMode cache_mode) {
    bool constexpr force_global = false;
    auto ctx = MakeCUDACtx(0);
    bst_idx_t n_samples{512}, n_features{12}, n_batches{3};
    std::vector<std::unique_ptr<RowPartitioner>> partitioners;
    auto rng = RandomDataGenerator{n_samples, n_features, sparsity}.Batches(n_batches);
    bst_bin_t n_bins = 16;
    std::shared_ptr<DMatrix> p_fmat;
    switch (cache_mode) {
      case kCopy:
      case kDirect: {
        p_fmat = rng.CacheHostRatio(0.5)
                     .Device(ctx.Device())
                     .Bins(n_bins)
                     .OnHost(true)
                     .MinPageCacheBytes(n_bins * n_features)
                     .GenerateExtMemQuantileDMatrix("cache", true);
        break;
      }
      case kNoCache: {
        p_fmat = rng.GenerateSparsePageDMatrix("cache", true);
        break;
      }
    }

    BatchParam p{n_bins, TrainParam::DftSparseThreshold()};
    if (cache_mode == kDirect) {
      p.prefetch_copy = false;
    } else if (cache_mode == kCopy) {
      p.prefetch_copy = true;
    }

    std::unique_ptr<FeatureGroups> fg;
    dh::device_vector<GradientPairInt64> single_hist;
    dh::device_vector<GradientPairInt64> multi_hist;

    auto gpair = GenerateGradientsFixedPoint(&ctx, n_samples).gpair;
    std::shared_ptr<common::HistogramCuts> cuts;

    std::size_t row_stride = 0;
    {
      /**
       * Multi page.
       */
      std::int32_t k{0};
      for (auto const& page : p_fmat->GetBatches<EllpackPage>(&ctx, p)) {
        auto impl = page.Impl();
        row_stride = impl->info.row_stride;
        if (k == 0) {
          // Initialization
          fg = std::make_unique<FeatureGroups>(impl->Cuts());
          auto init = GradientPairInt64{0, 0};
          multi_hist = decltype(multi_hist)(impl->Cuts().TotalBins(), init);
          single_hist = decltype(single_hist)(impl->Cuts().TotalBins(), init);
          cuts = std::make_shared<common::HistogramCuts>(impl->Cuts());
        }

        partitioners.emplace_back(std::make_unique<RowPartitioner>());
        partitioners.back()->Reset(&ctx, impl->Size(), impl->base_rowid);

        auto ridx = partitioners.at(k)->GetRows(0);
        auto d_histogram = dh::ToSpan(multi_hist);
        DeviceHistogramBuilder builder;
        builder.Reset(&ctx, HistMakerTrainParam::CudaDefaultNodes(d_histogram.size()),
                      d_histogram.size(), force_global);
        impl->Visit(&ctx, {}, [&](auto&& acc) {
          builder.BuildHistogram(&ctx, acc, *fg, gpair.View(ctx.Device()).Values(), ridx,
                                 d_histogram);
        });
        ++k;
      }
      ASSERT_EQ(k, n_batches);
    }

    {
      /**
       * Single page.
       */
      RowPartitioner partitioner;
      partitioner.Reset(&ctx, p_fmat->Info().num_row_, 0);

      auto concat = EllpackPageImpl(&ctx, cuts, sparsity == 0.0, row_stride, n_samples);
      std::vector<float> hess(p_fmat->Info().num_row_, 1.0f);
      std::size_t offset = 0;
      for (auto const& page : p_fmat->GetBatches<EllpackPage>(&ctx, p)) {
        bst_idx_t num_elements = concat.Copy(&ctx, page.Impl(), offset);
        offset += num_elements;
      }
      auto ridx = partitioner.GetRows(0);
      auto d_histogram = dh::ToSpan(single_hist);
      DeviceHistogramBuilder builder;
      builder.Reset(&ctx, HistMakerTrainParam::CudaDefaultNodes(d_histogram.size()),
                    d_histogram.size(), force_global);
      concat.Visit(&ctx, {}, [&](auto&& acc) {
        builder.BuildHistogram(&ctx, acc, *fg, gpair.View(ctx.Device()).Values(), ridx,
                               d_histogram);
      });
    }

    std::vector<GradientPairInt64> h_single(single_hist.size());
    thrust::copy(single_hist.begin(), single_hist.end(), h_single.begin());
    std::vector<GradientPairInt64> h_multi(multi_hist.size());
    thrust::copy(multi_hist.begin(), multi_hist.end(), h_multi.begin());

    for (std::size_t i = 0; i < single_hist.size(); ++i) {
      ASSERT_EQ(h_single[i].GetQuantisedGrad(), h_multi[i].GetQuantisedGrad()) << i;
      ASSERT_EQ(h_single[i].GetQuantisedHess(), h_multi[i].GetQuantisedHess());
    }
  }
};
}  // namespace

TEST_P(HistogramExternalMemoryTest, ExternalMemory) {
  std::apply(&HistogramExternalMemoryTest::Run, std::tuple_cat(std::make_tuple(this), GetParam()));
}

INSTANTIATE_TEST_SUITE_P(
    Histogram, HistogramExternalMemoryTest,
    ::testing::Combine(::testing::Values(0.0f, 0.2f, 0.8f),
                       ::testing::Values(kNoCache, kDirect, kCopy)),
    [](::testing::TestParamInfo<HistogramExternalMemoryTest::ParamType> const& info) {
      std::stringstream ss;
      ss << "sparsity_0" << (std::get<0>(info.param) * 10) << "_dcache_"
         << kCacheNames[static_cast<std::int32_t>(std::get<1>(info.param))];
      return ss.str();
    });

namespace {
enum class Layout : std::int32_t { kDense = 0, kDenseMissing = 1, kSparse = 2 };

std::ostream& operator<<(std::ostream& os, Layout layout) {
  constexpr char const* kNames[] = {"dense", "missing", "sparse"};
  return os << kNames[static_cast<std::int32_t>(layout)];
}

/**
 * @brief Input with known bins. The expected histogram is computed from the input alone,
 *        it doesn't depend on any other histogram implementation.
 */
struct HistInput {
  bst_idx_t n_samples;
  bst_feature_t n_features;
  // Bins of each feature. Uniform unless `skewed`, which makes `FeatureGroups` produce groups
  // of very different widths, since it packs features by bin count.
  std::vector<bst_bin_t> feature_bins;
  // Exclusive scan of `feature_bins`.
  std::vector<bst_bin_t> bin_ptrs;
  bst_target_t n_targets;
  // Bin index local to the feature, -1 for missing values. Row-major.
  std::vector<bst_bin_t> bins;
  linalg::Matrix<GradientPairInt64> gpair;
  std::vector<cuda_impl::RowIndexT> ridx;
  // Number of rows in each node.
  std::vector<std::size_t> sizes;

  HistInput(bst_idx_t n_samples, bst_feature_t n_features, bst_bin_t n_bins, bst_target_t n_targets,
            Layout layout, bool root, bool skewed = false)
      : n_samples{n_samples},
        n_features{n_features},
        feature_bins(n_features, n_bins),
        bin_ptrs(n_features + 1, 0),
        n_targets{n_targets},
        bins(n_samples * n_features),
        gpair{{n_samples, static_cast<bst_idx_t>(n_targets)}, DeviceOrd::CPU(), linalg::kF},
        ridx(n_samples) {
    if (skewed) {
      // The first half of the features have many bins, the second half have few. A group fits
      // a fixed number of bins, so the groups over the second half hold many more features.
      // The halves must not be interleaved, or every group would mix the two and the widths
      // would even out.
      for (bst_feature_t f = n_features / 2; f < n_features; ++f) {
        this->feature_bins[f] = std::max(bst_bin_t{2}, n_bins / 32);
      }
    }
    for (bst_feature_t f = 0; f < n_features; ++f) {
      this->bin_ptrs[f + 1] = this->bin_ptrs[f] + this->feature_bins[f];
    }

    std::mt19937 rng{2026};
    std::bernoulli_distribution missing_dist{0.3};
    for (bst_idx_t r = 0; r < n_samples; ++r) {
      for (bst_feature_t f = 0; f < n_features; ++f) {
        std::uniform_int_distribution<bst_bin_t> bin_dist{0, this->feature_bins[f] - 1};
        bool missing = false;
        switch (layout) {
          case Layout::kDense:
            break;
          case Layout::kDenseMissing:
            // A complete row keeps the row stride equal to the number of features.
            missing = r != 0 && missing_dist(rng);
            break;
          case Layout::kSparse:
            // No row is complete.
            missing = f == r % n_features || missing_dist(rng);
            break;
        }
        this->bins[r * n_features + f] = missing ? -1 : bin_dist(rng);
      }
    }

    // Exercise both words of each accumulator, including carries and negative gradients.
    std::uniform_int_distribution<std::int64_t> grad_dist{-(std::int64_t{1} << 40),
                                                          std::int64_t{1} << 40};
    std::uniform_int_distribution<std::int64_t> hess_dist{0, std::int64_t{1} << 40};
    for (auto& v : this->gpair.Data()->HostVector()) {
      v = GradientPairInt64{grad_dist(rng), hess_dist(rng)};
    }

    std::iota(this->ridx.begin(), this->ridx.end(), 0);
    if (root) {
      this->sizes = {n_samples};
    } else {
      std::shuffle(this->ridx.begin(), this->ridx.end(), rng);
      // Empty nodes and uneven row counts.
      this->sizes = {0, 1, 7, 0, 1000};
      auto n_used = std::accumulate(this->sizes.cbegin(), this->sizes.cend(), std::size_t{0});
      CHECK_GE(n_samples, n_used);
      this->sizes.push_back(n_samples - n_used);
      this->sizes.push_back(0);
    }
  }

  // Cut values are `b + 1` for bin `b` and the feature values are `b + 0.5`.
  [[nodiscard]] std::unique_ptr<EllpackPageImpl> MakeEllpack(Context const* ctx) const {
    auto p_cuts = std::make_shared<common::HistogramCuts>(this->n_features);
    p_cuts->cut_ptrs_.HostVector().assign(this->bin_ptrs.cbegin(), this->bin_ptrs.cend());
    std::vector<float> cut_values;
    for (bst_feature_t f = 0; f < this->n_features; ++f) {
      for (bst_bin_t b = 0; b < this->feature_bins[f]; ++b) {
        cut_values.push_back(b + 1.0f);
      }
    }
    p_cuts->cut_values_.HostVector() = std::move(cut_values);

    auto missing = std::numeric_limits<float>::quiet_NaN();
    linalg::Matrix<float> x{{this->n_samples, static_cast<bst_idx_t>(this->n_features)},
                            DeviceOrd::CPU()};
    auto& h_x = x.Data()->HostVector();
    std::transform(this->bins.cbegin(), this->bins.cend(), h_x.begin(),
                   [&](bst_bin_t b) { return b < 0 ? missing : b + 0.5f; });

    auto str = linalg::ArrayInterfaceStr(x.View(ctx->Device()));
    auto adapter = data::CupyAdapter{StringView{str}};
    dh::device_vector<bst_idx_t> row_counts(this->n_samples);
    auto row_stride =
        data::GetRowCounts(ctx, adapter.Value(), dh::ToSpan(row_counts), ctx->Device(), missing);
    bool is_dense =
        std::none_of(this->bins.cbegin(), this->bins.cend(), [](bst_bin_t b) { return b < 0; });
    return std::make_unique<EllpackPageImpl>(
        ctx, adapter.Value(), missing, is_dense, dh::ToSpan(row_counts),
        common::Span<FeatureType const>{}, row_stride, this->n_samples, p_cuts);
  }

  // One target-major histogram for each node.
  [[nodiscard]] std::vector<std::vector<GradientPairInt64>> Expected() {
    auto n_total_bins = this->bin_ptrs.back();
    auto h_gpair = this->gpair.HostView();
    std::vector<std::vector<GradientPairInt64>> hists;
    std::size_t beg = 0;
    for (auto n_rows : this->sizes) {
      auto& hist = hists.emplace_back(n_total_bins * this->n_targets);
      for (std::size_t i = beg; i < beg + n_rows; ++i) {
        auto r = this->ridx[i];
        for (bst_feature_t f = 0; f < this->n_features; ++f) {
          auto b = this->bins[r * this->n_features + f];
          if (b < 0) {
            continue;
          }
          for (bst_target_t t = 0; t < this->n_targets; ++t) {
            hist[t * n_total_bins + this->bin_ptrs[f] + b] += h_gpair(r, t);
          }
        }
      }
      beg += n_rows;
    }
    return hists;
  }
};

// Properties of the built input, for tests that require them.
struct BuildInfo {
  bst_idx_t n_symbols{0};
  std::size_t n_groups{0};
  bst_feature_t min_group_features{0}, max_group_features{0};
};

void TestBuildHistogram(bst_idx_t n_samples, bst_feature_t n_features, bst_bin_t n_bins,
                        bst_target_t n_targets, Layout layout, bool root, bool force_global,
                        bool small_groups, BuildInfo* info = nullptr, bool skewed = false) {
  auto ctx = MakeCUDACtx(0);
  HistInput input{n_samples, n_features, n_bins, n_targets, layout, root, skewed};
  auto expected = input.Expected();

  auto page = input.MakeEllpack(&ctx);
  ASSERT_EQ(page->IsDense(), layout == Layout::kDense);
  ASSERT_EQ(page->IsDenseCompressed(), layout != Layout::kSparse);

  auto shmem_bytes = HistShmemBytes(ctx.Ordinal());
  if (small_groups) {
    // Budget for four features per group with uniform bin counts.
    shmem_bytes = sizeof(GradientPairInt64) * n_bins * 4;
  }
  FeatureGroups fg{page->Cuts(), page->IsDenseCompressed(), shmem_bytes};
  if (small_groups && page->IsDenseCompressed()) {
    ASSERT_GT(fg.feature_segments.Size(), 3);
  }
  if (info) {
    auto const& fs = fg.feature_segments.ConstHostVector();
    bst_feature_t lo = fs.back(), hi = 0;
    for (std::size_t i = 1; i < fs.size(); ++i) {
      lo = std::min(lo, fs[i] - fs[i - 1]), hi = std::max(hi, fs[i] - fs[i - 1]);
    }
    *info = BuildInfo{page->NumSymbols(), fs.size() - 1, lo, hi};
  }

  bst_node_t n_nodes = input.sizes.size();
  DeviceHistogramBuilder builder;
  builder.Reset(&ctx, n_nodes, page->Cuts().TotalBins() * n_targets, force_global);
  std::vector<bst_node_t> nidx(n_nodes);
  std::iota(nidx.begin(), nidx.end(), 0);
  builder.AllocateHistograms(&ctx, nidx);

  dh::device_vector<cuda_impl::RowIndexT> ridx{input.ridx};
  std::vector<common::Span<cuda_impl::RowIndexT const>> ridxs;
  std::vector<common::Span<GradientPairInt64>> hists;
  std::size_t beg = 0;
  for (bst_node_t i = 0; i < n_nodes; ++i) {
    ridxs.emplace_back(dh::ToSpan(ridx).subspan(beg, input.sizes[i]));
    hists.push_back(builder.GetNodeHistogram(i));
    beg += input.sizes[i];
  }
  builder.BuildHistogram(&ctx, page->GetDeviceEllpack(&ctx, {}), fg, input.gpair.View(ctx.Device()),
                         ridxs, hists);

  for (bst_node_t i = 0; i < n_nodes; ++i) {
    std::vector<GradientPairInt64> got(hists[i].size());
    dh::CopyDeviceSpanToVector(&got, hists[i]);
    ASSERT_EQ(got.size(), expected[i].size());
    for (std::size_t j = 0; j < got.size(); ++j) {
      ASSERT_EQ(got[j], expected[i][j]) << "node:" << i << " bin:" << j;
    }
  }
}

class HistogramBuildTest
    : public ::testing::TestWithParam<std::tuple<Layout, bst_target_t, bool, bool, bool>> {};

std::string HistogramBuildName(
    ::testing::TestParamInfo<HistogramBuildTest::ParamType> const& info) {
  auto [layout, n_targets, root, force_global, small_groups] = info.param;
  std::stringstream ss;
  ss << layout << "_targets_" << n_targets << (root ? "_root" : "_nodes")
     << (force_global ? "_global" : "_shared") << (small_groups ? "_small_groups" : "_dft_groups");
  return ss.str();
}
}  // namespace

TEST_P(HistogramBuildTest, Build) {
  auto [layout, n_targets, root, force_global, small_groups] = this->GetParam();
  TestBuildHistogram(1 << 13, 37, 16, n_targets, layout, root, force_global, small_groups);
}

INSTANTIATE_TEST_SUITE_P(
    Histogram, HistogramBuildTest,
    ::testing::Combine(::testing::Values(Layout::kDense, Layout::kDenseMissing, Layout::kSparse),
                       ::testing::Values<bst_target_t>(1, 3), ::testing::Bool(), ::testing::Bool(),
                       ::testing::Bool()),
    HistogramBuildName);

// Sub-segments spanning multiple tiles.
TEST(Histogram, BuildLarge) {
  auto n_samples = std::max<bst_idx_t>(1 << 21, static_cast<bst_idx_t>(curt::GetMpCnt(0)) << 14);
  TestBuildHistogram(n_samples, 2, 256, /*n_targets=*/2, Layout::kDense, /*root=*/false,
                     /*force_global=*/false, /*small_groups=*/false);
}

// Inputs needing more than one feature group: many bins with uniform widths, and uneven bin
// counts, which make `FeatureGroups` produce groups of unequal width. The sparse layout
// additionally stores global bin indices wider than 16 bits, and has a single group, so it
// cannot be skewed.
TEST(Histogram, BuildMultiGroup) {
  for (auto [n_features, skewed] : {std::pair{257, false}, std::pair{192, true}}) {
    for (auto layout : {Layout::kDense, Layout::kDenseMissing, Layout::kSparse}) {
      if (skewed && layout == Layout::kSparse) {
        continue;
      }
      BuildInfo info;
      ASSERT_NO_FATAL_FAILURE(TestBuildHistogram(1 << 12, n_features, 256, /*n_targets=*/3, layout,
                                                 /*root=*/false, /*force_global=*/false,
                                                 /*small_groups=*/false, &info, skewed))
          << layout << " skewed:" << skewed;
      if (layout == Layout::kSparse) {
        ASSERT_GT(info.n_symbols, 1 << 16);
      } else {
        ASSERT_GT(info.n_groups, 1);
      }
      // The premise of the skewed profile. Safe on any device: the narrow groups are
      // `budget / 256` features wide and the wide ones `min(96, budget / 8)`, and the shared
      // memory budget is capped at 6144 bins.
      if (skewed) {
        ASSERT_GT(info.max_group_features, info.min_group_features * 2);
      }
    }
  }
}
}  // namespace xgboost::tree
