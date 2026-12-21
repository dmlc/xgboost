/**
 * Copyright 2019-2026, XGBoost Contributors
 */
#include <gtest/gtest.h>
#include <thrust/device_vector.h>
#include <xgboost/base.h>  // for bst_bin_t
#include <xgboost/data.h>

#include <algorithm>  // for shuffle
#include <array>
#include <cstddef>  // for size_t
#include <limits>   // for numeric_limits
#include <numeric>  // for partial_sum
#include <random>   // for mt19937
#include <vector>   // for vector

#include "../../../include/xgboost/logging.h"
#include "../../../src/common/cuda_compat.cuh"  // for CUDA compatibility
#include "../../../src/common/cuda_context.cuh"
#include "../../../src/common/device_helpers.cuh"
#include "../../../src/common/hist_util.h"
#include "../../../src/common/quantile_select.cuh"
#include "../data/test_array_interface.h"
#include "../filesystem.h"  // for TemporaryDirectory
#include "../helpers.h"
#include "test_hist_util.h"

namespace xgboost::common {

TEST(HistUtil, DeviceSketchPeakMemory) {
  auto ctx = MakeCUDACtx(0);
  int num_columns = 2048;
  int num_rows = 32768;
  int num_bins = 256;
  auto x = GenerateRandom(num_rows, num_columns);
  auto dmat = GetDMatrixFromData(x, num_rows, num_columns);

  dh::GlobalMemoryLogger().Clear();
  ConsoleLogger::Configure({{"verbosity", "3"}});
  [[maybe_unused]] auto cuts = DeviceSketch(&ctx, dmat.get(), num_bins);
  ConsoleLogger::Configure({{"verbosity", "0"}});

  auto constexpr kPeakMemoryCeiling = static_cast<std::size_t>(1400) << 20;
  EXPECT_LE(dh::GlobalMemoryLogger().PeakMemory(), kPeakMemoryCeiling);
}

TEST(HistUtil, DeviceSketchWeightsPeakMemory) {
  auto ctx = MakeCUDACtx(0);
  int num_columns = 2048;
  int num_rows = 32768;
  int num_bins = 256;
  auto x = GenerateRandom(num_rows, num_columns);
  auto dmat = GetDMatrixFromData(x, num_rows, num_columns);
  dmat->Info().weights_.HostVector() = GenerateRandomWeights(num_rows);

  dh::GlobalMemoryLogger().Clear();
  ConsoleLogger::Configure({{"verbosity", "3"}});
  [[maybe_unused]] auto cuts = DeviceSketch(&ctx, dmat.get(), num_bins);
  ConsoleLogger::Configure({{"verbosity", "0"}});

  auto constexpr kPeakMemoryCeiling = static_cast<std::size_t>(2100) << 20;
  EXPECT_LE(dh::GlobalMemoryLogger().PeakMemory(), kPeakMemoryCeiling);
}

TEST(HistUtil, DeviceSketchDeterminism) {
  auto ctx = MakeCUDACtx(0);
  // Exercise multiple histogram blocks per feature.
  int num_rows = 1 << 18;
  int num_columns = 5;
  int num_bins = 256;
  auto x = GenerateRandom(num_rows, num_columns);
  auto dmat = GetDMatrixFromData(x, num_rows, num_columns);
  for (bool weighted : {false, true}) {
    if (weighted) {
      dmat->Info().weights_.HostVector() = GenerateRandomWeights(num_rows);
    }
    auto reference = DeviceSketch(&ctx, dmat.get(), num_bins);
    for (int i = 0; i < 5; ++i) {
      auto cuts = DeviceSketch(&ctx, dmat.get(), num_bins);
      ASSERT_EQ(reference.Ptrs(), cuts.Ptrs());
      ASSERT_EQ(reference.Values(), cuts.Values());
    }
  }
}

TEST(HistUtil, DeviceSketchCutInvariants) {
  auto ctx = MakeCUDACtx(0);
  auto bin_sizes = {2, 16, 256, 512};
  auto sizes = {100, 1000, 1500};
  std::array<bool, 2> weighted = {false, true};
  int constexpr kNumColumns = 5;
  for (auto num_rows : sizes) {
    auto data = GenerateRandom(num_rows, kNumColumns);
    std::vector<FeatureType> ft(kNumColumns, FeatureType::kNumerical);
    for (std::size_t ridx = 0; ridx < static_cast<std::size_t>(num_rows); ++ridx) {
      data[ridx * kNumColumns + 1] = static_cast<float>(ridx % 7);
      data[ridx * kNumColumns + 2] = static_cast<float>(ridx % 5);
      data[ridx * kNumColumns + 4] = static_cast<float>(ridx % 17);
    }
    ft[1] = FeatureType::kCategorical;
    ft[4] = FeatureType::kCategorical;

    HostDeviceVector<float> x{data};
    common::TemporaryDirectory temp;
    std::vector<std::shared_ptr<DMatrix>> matrices{
        GetDMatrixFromData(data, num_rows, kNumColumns),
        GetExternalMemoryDMatrixFromData(x, num_rows, kNumColumns, temp)};
    for (auto const& dmat : matrices) {
      dmat->Info().feature_types.HostVector() = ft;
      for (bool use_weights : weighted) {
        if (use_weights) {
          dmat->Info().weights_.HostVector() = GenerateRandomWeights(num_rows);
        } else {
          dmat->Info().weights_.HostVector().clear();
        }
        for (auto num_bins : bin_sizes) {
          auto cuts = DeviceSketch(&ctx, dmat.get(), num_bins);
          ValidateCuts(cuts, dmat.get(), num_bins);
        }
      }
    }
  }
}

TEST(HistUtil, AdapterSketch) {
  auto ctx = MakeCUDACtx(0);
  auto bin_sizes = {2, 16, 256, 512};
  auto sizes = {100, 1000, 1500};
  int num_columns = 5;
  for (auto num_rows : sizes) {
    auto x = GenerateRandom(num_rows, num_columns);
    auto dmat = GetDMatrixFromData(x, num_rows, num_columns);
    for (auto num_bins : bin_sizes) {
      auto dmat_cuts = DeviceSketch(&ctx, dmat.get(), num_bins);
      auto x_device = thrust::device_vector<float>(x);
      auto adapter = AdapterFromData(x_device, num_rows, num_columns);
      HostDeviceVector<FeatureType> ft;
      SketchContainer sketch_container(ft, num_bins, adapter.NumColumns(), DeviceOrd::CUDA(0));
      MetaInfo info;
      AdapterDeviceSketch(&ctx, adapter.Value(), num_bins, info,
                          std::numeric_limits<float>::quiet_NaN(), &sketch_container);
      common::HistogramCuts adapter_cuts = sketch_container.MakeCuts(&ctx);
      EXPECT_EQ(dmat_cuts.Values(), adapter_cuts.Values());
      EXPECT_EQ(dmat_cuts.Ptrs(), adapter_cuts.Ptrs());
    }
  }
}

TEST(HistUtil, GroupWeightsEquivalentToRowWeightsOnDevice) {
  size_t constexpr kRows = 300, kCols = 20, kBins = 256;
  size_t constexpr kGroups = 10;
  HostDeviceVector<float> storage;
  auto interface_str = RandomDataGenerator{kRows, kCols, 0}
                           .Device(DeviceOrd::CUDA(0))
                           .GenerateArrayInterface(&storage);
  auto ctx = MakeCUDACtx(0);
  std::vector<bst_group_t> group_sizes(kGroups, kRows / kGroups);
  std::vector<bst_group_t> group_ptr(kGroups + 1, 0);
  std::partial_sum(group_sizes.begin(), group_sizes.end(), group_ptr.begin() + 1);
  std::vector<float> group_weights(kGroups);
  for (size_t i = 0; i < group_weights.size(); ++i) {
    group_weights[i] = static_cast<float>(i + 1) / static_cast<float>(kGroups);
  }

  auto make_adapter_cuts = [&] {
    MetaInfo info;
    info.SetInfo(ctx, "group", Make1dInterfaceTest(group_sizes.data(), group_sizes.size()));
    info.weights_.HostVector() = group_weights;
    info.weights_.SetDevice(DeviceOrd::CUDA(0));
    info.num_row_ = kRows;
    info.num_col_ = kCols;

    data::CupyAdapter adapter(interface_str);
    HostDeviceVector<FeatureType> ft;
    SketchContainer sketch{ft, static_cast<bst_bin_t>(kBins), static_cast<bst_feature_t>(kCols),
                           DeviceOrd::CUDA(0)};
    AdapterDeviceSketch(&ctx, adapter.Value(), kBins, info, std::numeric_limits<float>::quiet_NaN(),
                        &sketch);
    return sketch.MakeCuts(&ctx);
  };

  auto grouped_cuts = make_adapter_cuts();

  auto grouped = GetDMatrixFromData(storage.HostVector(), kRows, kCols);
  grouped->Info().SetInfo(ctx, "group",
                          Make1dInterfaceTest(group_sizes.data(), group_sizes.size()));
  grouped->Info().SetInfo(ctx, "weight",
                          Make1dInterfaceTest(group_weights.data(), group_weights.size()));
  auto device_grouped_cuts = DeviceSketch(&ctx, grouped.get(), kBins);

  auto per_row = GetDMatrixFromData(storage.HostVector(), kRows, kCols);
  std::vector<float> row_weights(kRows);
  for (size_t i = 0; i < row_weights.size(); ++i) {
    auto gidx = dh::SegmentId(Span{group_ptr.data(), group_ptr.size()}, i);
    row_weights[i] = group_weights[gidx];
  }
  per_row->Info().SetInfo(ctx, "weight",
                          Make1dInterfaceTest(row_weights.data(), row_weights.size()));
  auto row_cuts = DeviceSketch(&ctx, per_row.get(), kBins);

  ASSERT_EQ(device_grouped_cuts.Values(), row_cuts.Values());
  ASSERT_EQ(device_grouped_cuts.Ptrs(), row_cuts.Ptrs());
  ASSERT_EQ(grouped_cuts.Values(), row_cuts.Values());
  ASSERT_EQ(grouped_cuts.Ptrs(), row_cuts.Ptrs());
}

// For ranking data on GPU, sketching with group weights and Hessian should match sketching
// with the equivalent per-row weights after expanding each group weight onto its rows.
TEST(HistUtil, DeviceSketchWithHessianLTR) {
  auto ctx = MakeCUDACtx(0);
  bst_feature_t constexpr kFeatures = 5;
  bst_group_t constexpr kGroups = 3;
  std::vector<bst_idx_t> sizes = {1, 2, 256, 512, 1000, 1500};
  std::vector<bst_bin_t> bin_sizes = {2, 16, 256, 512};

  for (auto n_samples : sizes) {
    auto x = GenerateRandom(n_samples, kFeatures);
    std::vector<bst_group_t> gptr(kGroups + 1, 0);
    gptr[1] = n_samples / kGroups;
    gptr[2] = n_samples / kGroups + gptr[1];
    gptr.back() = n_samples;

    HostDeviceVector<float> hessian;
    auto& h_hess = hessian.HostVector();
    h_hess = GenerateRandomWeights(n_samples);
    std::mt19937 rng(0);
    std::shuffle(h_hess.begin(), h_hess.end(), rng);
    hessian.SetDevice(ctx.Device());
    auto p_fmat = GetDMatrixFromData(x, n_samples, kFeatures);
    std::vector<std::vector<float>> group_weight_cases = {std::vector<float>(kGroups, 1.0f),
                                                          GenerateRandomWeights(kGroups)};
    for (auto n_bins : bin_sizes) {
      for (auto const& group_weights : group_weight_cases) {
        p_fmat->Info().group_ptr_ = gptr;
        p_fmat->Info().weights_.HostVector() = group_weights;

        auto cuts_hess =
            DeviceSketchWithHessian(&ctx, p_fmat.get(), n_bins, hessian.ConstDeviceSpan());
        p_fmat->Info().weights_.Resize(p_fmat->Info().num_row_);
        for (std::size_t i = 0; i < h_hess.size(); ++i) {
          auto gidx = dh::SegmentId(Span{gptr.data(), gptr.size()}, i);
          p_fmat->Info().weights_.HostVector()[i] = group_weights[gidx] * h_hess[i];
        }
        p_fmat->Info().group_ptr_.clear();
        ValidateCuts(cuts_hess, p_fmat.get(), n_bins);

        auto cuts = DeviceSketch(&ctx, p_fmat.get(), n_bins);
        ValidateCuts(cuts, p_fmat.get(), n_bins);
        ASSERT_EQ(cuts.Values().size(), cuts_hess.Values().size());
        for (std::size_t i = 0; i < cuts.Values().size(); ++i) {
          EXPECT_NEAR(cuts.Values()[i], cuts_hess.Values()[i], 1e-4f);
        }
      }
    }
  }
}
}  // namespace xgboost::common
