/**
 * Copyright 2020-2026, XGBoost contributors
 */
#include <gtest/gtest.h>
#include <thrust/fill.h>

#include <algorithm>

#include "../../../src/collective/allreduce.h"
#include "../../../src/common/quantile.cuh"
#include "../../../src/common/quantile_select.cuh"
#include "../collective/test_worker.h"  // for TestDistributedGlobal
#include "../helpers.h"
#include "test_hist_util.h"
#include "test_quantile.h"

namespace xgboost {
namespace {
struct IsSorted {
  XGBOOST_DEVICE bool operator()(common::SketchEntry const& a, common::SketchEntry const& b) const {
    return a.value < b.value;
  }
};

auto MakeHostSummary(std::vector<std::pair<float, float>> const& items)
    -> common::WQSummaryContainer {
  common::WQSummaryContainer summary;
  summary.Reserve(items.size());
  summary.SetFromSorted(items);
  return summary;
}

auto CopySummaryEntries(common::WQSummaryContainer const& summary)
    -> std::vector<common::SketchEntry> {
  auto entries = summary.Entries();
  return {entries.cbegin(), entries.cend()};
}

struct HostSketchView {
  std::vector<common::SketchEntry> data;
  std::vector<bst_idx_t> columns_ptr;
};

struct DeviceSummary {
  dh::device_vector<common::SketchEntry> entries;
  dh::device_vector<bst_idx_t> columns_ptr;
  std::size_t rows;
};

auto MakeDeviceSummary(std::vector<std::vector<float>> const& columns,
                       std::vector<std::vector<float>> const* weights = nullptr) -> DeviceSummary {
  std::vector<common::SketchEntry> entries;
  std::vector<bst_idx_t> ptr{0};
  for (std::size_t c = 0; c < columns.size(); ++c) {
    std::vector<std::pair<float, float>> items;
    for (std::size_t i = 0; i < columns[c].size(); ++i) {
      items.emplace_back(columns[c][i], weights ? (*weights)[c][i] : 1.0f);
    }
    auto summary = MakeHostSummary(items);
    auto column = summary.Entries();
    entries.insert(entries.end(), column.begin(), column.end());
    ptr.push_back(entries.size());
  }
  return {dh::device_vector<common::SketchEntry>{entries}, dh::device_vector<bst_idx_t>{ptr},
          columns.empty() ? 0 : columns.front().size()};
}

auto MakeSyntheticBatch(std::size_t rows, bst_feature_t cols, std::int32_t seed = 0,
                        bool weighted = false, bool with_duplicates = true,
                        std::size_t batch_idx = 0) -> DeviceSummary {
  std::vector<std::vector<float>> columns(cols);
  std::vector<std::vector<float>> weights(cols);
  for (bst_feature_t c = 0; c < cols; ++c) {
    auto base = static_cast<float>(c) * 1000.0f + static_cast<float>(seed % 97) * 10.0f +
                static_cast<float>(batch_idx) * 1000.0f;
    for (std::size_t r = 0; r < rows; ++r) {
      float value;
      if (with_duplicates) {
        value = base + static_cast<float>(r / 2);
      } else {
        auto jitter = static_cast<float>((seed + c * 17 + r * 13) % 7) * 1e-3f;
        value = base + static_cast<float>(r) + jitter;
      }
      columns[c].push_back(value);
      if (weighted) {
        auto weight = 0.5f + static_cast<float>((seed + c * 19 + r * 23) % 11) * 0.25f;
        weights[c].push_back(weight);
      }
    }
  }
  return weighted ? MakeDeviceSummary(columns, &weights) : MakeDeviceSummary(columns);
}

auto CopySketchToHost(xgboost::common::Span<common::SketchEntry const> data,
                      xgboost::common::Span<bst_idx_t const> columns_ptr) -> HostSketchView {
  HostSketchView out;
  out.data.resize(data.size());
  out.columns_ptr.resize(columns_ptr.size());
  dh::CopyDeviceSpanToVector(&out.data, data);
  dh::CopyDeviceSpanToVector(&out.columns_ptr, columns_ptr);
  return out;
}

[[nodiscard]] auto ExpectedSketchEntriesPerFeature(bst_bin_t n_bins, std::size_t rows_seen)
    -> std::size_t {
  auto num_rows = std::max<std::size_t>(1, rows_seen);
  auto eps = common::SketchEpsilon(n_bins, num_rows);
  auto limit = common::WQSketch::LimitSizeLevel(num_rows, eps);
  return std::min(limit, num_rows);
}

void ValidateSketchInvariants(HostSketchView const& sketch, bool with_error = false) {
  ASSERT_FALSE(sketch.columns_ptr.empty());
  ASSERT_EQ(sketch.columns_ptr.front(), 0);
  ASSERT_TRUE(std::is_sorted(sketch.columns_ptr.begin(), sketch.columns_ptr.end()));
  ASSERT_EQ(static_cast<std::size_t>(sketch.columns_ptr.back()), sketch.data.size());
  for (size_t i = 1; i < sketch.columns_ptr.size(); ++i) {
    auto column_id = i - 1;
    auto beg = sketch.columns_ptr[column_id];
    auto end = sketch.columns_ptr[i];

    auto column = common::Span<common::SketchEntry const>{sketch.data}.subspan(beg, end - beg);
    ASSERT_TRUE(std::is_sorted(column.begin(), column.end(), IsSorted{}));
    ASSERT_TRUE(std::adjacent_find(column.begin(), column.end(),
                                   [](common::SketchEntry const& l, common::SketchEntry const& r) {
                                     return l.value == r.value;
                                   }) == column.end());
    for (size_t idx = 1; idx < column.size(); ++idx) {
      float prev_rmin = column[idx - 1].rmin;
      float prev_rmax = column[idx - 1].rmax;
      float rmin_next = column[idx].RMinNext();
      if (with_error) {
        ASSERT_GE(column[idx].rmin + column[idx].rmin * kRtEps, prev_rmin);
        ASSERT_GE(column[idx].rmax + column[idx].rmin * kRtEps, prev_rmax);
        ASSERT_GE(column[idx].rmax + column[idx].rmin * kRtEps, rmin_next);
      } else {
        ASSERT_GE(column[idx].rmin, prev_rmin);
        ASSERT_GE(column[idx].rmax, prev_rmax);
        ASSERT_GE(column[idx].rmax, rmin_next);
      }
    }
  }
}

void AssertSameSketchOnAllWorkers(HostSketchView const& sketch) {
  constexpr std::int32_t kRoot = 0;
  Context cpu_ctx;

  auto ptrs = sketch.columns_ptr;
  auto ptr_size = static_cast<std::int64_t>(ptrs.size());
  auto rc = collective::Broadcast(&cpu_ctx, linalg::MakeVec(&ptr_size, 1), kRoot);
  SafeColl(rc);
  if (collective::GetRank() != kRoot) {
    ptrs.resize(ptr_size);
  }
  if (ptr_size != 0) {
    rc = collective::Broadcast(&cpu_ctx, linalg::MakeVec(ptrs.data(), ptrs.size()), kRoot);
    SafeColl(rc);
  }
  ASSERT_EQ(sketch.columns_ptr, ptrs);

  auto data = sketch.data;
  auto data_size = static_cast<std::int64_t>(data.size());
  rc = collective::Broadcast(&cpu_ctx, linalg::MakeVec(&data_size, 1), kRoot);
  SafeColl(rc);
  if (collective::GetRank() != kRoot) {
    data.resize(data_size);
  }
  if (data_size != 0) {
    rc = collective::Broadcast(&cpu_ctx, linalg::MakeVec(data.data(), data.size()), kRoot);
    SafeColl(rc);
  }

  ASSERT_EQ(sketch.data.size(), data.size());
  for (size_t i = 0; i < sketch.data.size(); ++i) {
    ASSERT_FLOAT_EQ(sketch.data[i].value, data[i].value);
    ASSERT_FLOAT_EQ(sketch.data[i].rmin, data[i].rmin);
    ASSERT_FLOAT_EQ(sketch.data[i].rmax, data[i].rmax);
    ASSERT_FLOAT_EQ(sketch.data[i].wmin, data[i].wmin);
  }
}
}  // namespace

namespace common {
namespace {
void DoGPUContainerProperty(quantile_test::ContainerCase const& c) {
  auto ctx = MakeCUDACtx(0);
  auto ft = quantile_test::FeatureTypes(c);
  auto m = RandomDataGenerator{c.rows, c.cols, c.sparsity}
               .Seed(c.seed)
               .Lower(.0f)
               .Upper(1.0f)
               .Type(ft)
               .MaxCategory(13)
               .GenerateDMatrix();
  if (c.weights == quantile_test::WeightKind::kRow) {
    m->Info().weights_.HostVector() = quantile_test::GenerateWeights(c.rows, c.seed + 1024);
  }
  auto cuts = DeviceSketch(&ctx, m.get(), c.max_bin);
  auto columns = quantile_test::CollectWeightedColumns(m.get());
  quantile_test::ValidateContainerCuts(c, cuts, m.get(), columns);
}

void DoMGPURowSplitProperty(quantile_test::ContainerCase const& c) {
  auto const world = collective::GetWorldSize();
  auto const rank = collective::GetRank();
  auto ctx = MakeCUDACtx(GPUIDX);
  auto ft = quantile_test::FeatureTypes(c);
  auto full_m = RandomDataGenerator{c.rows * static_cast<std::size_t>(world), c.cols, c.sparsity}
                    .Seed(c.seed)
                    .Lower(.0f)
                    .Upper(1.0f)
                    .Type(ft)
                    .MaxCategory(13)
                    .GenerateDMatrix();
  if (c.weights == quantile_test::WeightKind::kRow) {
    full_m->Info().weights_.HostVector() =
        quantile_test::GenerateWeights(c.rows * static_cast<std::size_t>(world), c.seed + 4096);
  }

  std::vector<std::int32_t> ridxs(c.rows);
  auto row_begin = static_cast<std::size_t>(rank) * c.rows;
  std::iota(ridxs.begin(), ridxs.end(), static_cast<std::int32_t>(row_begin));
  auto m =
      std::shared_ptr<DMatrix>{full_m->Slice(Span<std::int32_t const>{ridxs.data(), ridxs.size()})};

  auto cuts = DeviceSketch(&ctx, m.get(), c.max_bin);
  collective::Finalize();
  CHECK_EQ(collective::GetWorldSize(), 1);

  auto columns = quantile_test::CollectWeightedColumns(full_m.get());
  quantile_test::ValidateContainerCuts(c, cuts, full_m.get(), columns);
}

}  // anonymous namespace

TEST(GPUQuantileProperty, Invariants) {
  for (auto const& c : quantile_test::ContainerAnchorCases()) {
    SCOPED_TRACE(c.name);
    DoGPUContainerProperty(c);
  }
}

TEST(GPUQuantileProperty, RowSplit) {
#if defined(XGBOOST_USE_NCCL)
  auto n_gpus = curt::AllVisibleGPUs();
#endif  // defined(XGBOOST_USE_NCCL)
  for (auto const& c : quantile_test::ContainerAnchorCases()) {
#if defined(XGBOOST_USE_NCCL)
    collective::TestDistributedGlobal(
        n_gpus,
        [&] {
          SCOPED_TRACE(c.name);
          DoMGPURowSplitProperty(c);
        },
        false);
#endif  // defined(XGBOOST_USE_NCCL)
  }
}

TEST(GPUQuantile, WeightedMultiSelect) {
  auto ctx = MakeCUDACtx(0);
  // Exercise all three root widths, including scans across multiple groups of 256 bins.
  for (auto [rows, bins] :
       {std::pair<std::size_t, int>{128, 4}, {512, 4}, {2048, 4}, {8192, 64}, {65536, 512}}) {
    SCOPED_TRACE(rows);
    MetaInfo info;
    auto& weights = info.weights_.HostVector();
    weights.resize(rows, 1.0f);
    std::fill_n(weights.begin(), rows / 2, 0.0f);
    std::vector<float> data(rows * 2);
    for (std::size_t i = 0; i < rows; ++i) {
      data[2 * i] = i;
      data[2 * i + 1] = i == 1 ? 1.0f : 2.0f * (i % 2);
    }
    thrust::device_vector<float> x(data);
    auto adapter = AdapterFromData(x, rows, 2);
    SketchContainer sketch(HostDeviceVector<FeatureType>{}, bins, 2, ctx.Device());
    AdapterDeviceSketch(&ctx, adapter.Value(), bins, info, NAN, &sketch);
    auto h = CopySketchToHost(sketch.Data(), sketch.ColumnsPtr());

    // Only the upper half contributes to interior ranks. Both endpoints survive.
    auto slots = SketchSummaryBudget(bins, rows);
    ASSERT_EQ(h.columns_ptr, (std::vector<bst_idx_t>{0, slots, slots + 3}));
    EXPECT_EQ(h.data.front().value, 0);
    EXPECT_EQ(h.data[slots - 1].value, rows - 1);
    for (std::size_t j = 1; j < slots - 1; ++j) {
      auto rank = j * (rows / 2) / (slots - 1);
      EXPECT_EQ(h.data[j].value, rows / 2 + rank);
      EXPECT_EQ(h.data[j].rmin, rank);
    }
    // The second column has only three values. Keep the single zero-weight 1.
    EXPECT_EQ(h.data[slots + 1].value, 1);
    EXPECT_EQ(h.data[slots + 1].wmin, 0);
  }
}

TEST(GPUQuantile, MultiSelectMatchesMergedWindows) {
  auto ctx = MakeCUDACtx(0);
  // Each half fits exactly. Only the combined summary needs pruning.
  constexpr int kRows = 16, kBins = 4;
  std::vector<float> values(kRows);
  std::iota(values.begin(), values.end(), 0.0f);
  thrust::device_vector<float> x(values);
  auto adapter = AdapterFromData(x, kRows, 1);
  MetaInfo info;
  info.weights_.HostVector().assign(kRows, 1.0f);
  info.weights_.HostVector().front() = 5.0f;
  auto cuts = [&](std::size_t window) {
    SketchContainer sketch(HostDeviceVector<FeatureType>{}, kBins, 1, ctx.Device());
    for (std::size_t i = 0; i < kRows; i += window) {
      detail::MultiSelect(&ctx, adapter.Value(), {i, i + window}, NAN, info, kBins, &sketch);
    }
    return sketch.MakeCuts(&ctx);
  };
  auto direct = cuts(kRows);
  auto merged = cuts(kRows / 2);
  EXPECT_EQ(merged.Values(), direct.Values());
}

TEST(GPUQuantile, MultiSelectDuplicateRanks) {
  auto ctx = MakeCUDACtx(0);
  constexpr int kBins = 8;
  for (int rows : {128, 1024, 8192}) {
    SCOPED_TRACE(rows);
    // Every value occurs twice. Several ranks land on the same pair of signed zeros.
    MetaInfo info;
    std::vector<float> data(rows);
    auto& weights = info.weights_.HostVector();
    weights.resize(rows);
    std::vector<std::pair<float, float>> sorted;
    for (int i = 0; i < rows; ++i) {
      float value = i % (rows / 2) - rows / 4;
      if (value == 0 && i >= rows / 2) {
        value = -0.0f;
      }
      data[i] = value;
      weights[i] = value == 0 ? rows : 1 + i % 3;
      sorted.emplace_back(value, weights[i]);
    }
    thrust::device_vector<float> x(data);
    auto adapter = AdapterFromData(x, rows, 1);
    SketchContainer sketch{HostDeviceVector<FeatureType>{}, kBins, 1, ctx.Device()};
    AdapterDeviceSketch(&ctx, adapter.Value(), kBins, info, NAN, &sketch);
    auto result = CopySketchToHost(sketch.Data(), sketch.ColumnsPtr());

    // Query a full sorted summary, keeping each selected run only once.
    std::sort(sorted.begin(), sorted.end());
    auto summary = MakeHostSummary(sorted);
    auto entries = summary.Entries();
    auto slots = SketchSummaryBudget(kBins, rows);
    std::vector<SketchEntry> expected{entries.front()};
    for (std::size_t j = 1; j + 1 < slots; ++j) {
      double rank = j * static_cast<double>(entries.back().rmax) / (slots - 1);
      auto it = std::find_if(entries.begin(), entries.end(),
                             [=](auto const& e) { return e.rmax > rank; });
      ASSERT_NE(it, entries.end());
      if (it->value != expected.back().value) {
        expected.push_back(*it);
      }
    }
    if (expected.back().value != entries.back().value) {
      expected.push_back(entries.back());
    }
    ASSERT_EQ(result.data.size(), expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
      EXPECT_EQ(result.data[i].value, expected[i].value);
      EXPECT_EQ(result.data[i].rmin, expected[i].rmin);
      EXPECT_EQ(result.data[i].rmax, expected[i].rmax);
      EXPECT_EQ(result.data[i].wmin, expected[i].wmin);
    }
  }
}

TEST(GPUQuantile, MultiSelectPackedColumns) {
  auto ctx = MakeCUDACtx(0);
  // Interleave empty, short, and full columns with different summary budgets.
  constexpr int kRows = 1500;
  std::vector<int> counts{1025, 3, 129, 0, kRows, 1, 128, 1024};
  std::vector<float> data(kRows * counts.size(), NAN);
  for (std::size_t col = 0; col < counts.size(); ++col) {
    for (int i = 0; i < counts[col]; ++i) {
      data[i * counts.size() + col] = col * kRows + i;
    }
  }
  auto m = GetDMatrixFromData(data, kRows, counts.size());
  for (auto bins : {16, kRows}) {
    ValidateCuts(DeviceSketch(&ctx, m.get(), bins), m.get(), bins);
  }
}

TEST(GPUQuantile, MultiSelectSparseWindow) {
  auto ctx = MakeCUDACtx(0);
  SparsePage page;
  page.SetBaseRowId(2);
  page.offset.HostVector() = {0, 2, 2, 4, 6, 8};
  page.data.HostVector() = {{0, 99}, {2, 1}, {1, 5}, {2, 2}, {0, 3}, {1, 5}, {0, 4}, {3, 99}};
  // Exclude both 99s. Column 2 needs its own scale to retain its small weights.
  constexpr float kSmall = 0x1p-80f;
  MetaInfo info;
  info.num_col_ = 4;
  info.num_row_ = 7;
  info.weights_.HostVector() = {7, 7, kSmall, 7, 2 * kSmall, 1, 2};
  auto check_window = [&] {
    SketchContainer sketch(HostDeviceVector<FeatureType>{}, 16, 4, ctx.Device());
    detail::MultiSelectSparse(&ctx, page, {1, 7}, info, {}, 16, &sketch);
    auto h = CopySketchToHost(sketch.Data(), sketch.ColumnsPtr());
    ASSERT_EQ(h.columns_ptr, (std::vector<bst_idx_t>{0, 2, 3, 5, 5}));
    EXPECT_EQ(h.data[1].rmax, 3);
    EXPECT_EQ(h.data[4].rmax, 3 * kSmall);
  };
  // Row offsets and entries can be resident independently.
  check_window();
  page.offset.SetDevice(ctx.Device());
  page.offset.ConstDevicePointer();
  check_window();
  page.data.SetDevice(ctx.Device());
  page.data.ConstDevicePointer();
  check_window();
}

TEST(GPUQuantile, MultiSelectWeightOverflow) {
  auto ctx = MakeCUDACtx(0);
  thrust::device_vector<float> x(std::vector<float>{1, 2});
  auto adapter = AdapterFromData(x, 2, 1);
  MetaInfo info;
  info.weights_.HostVector().assign(2, std::numeric_limits<float>::max());
  SketchContainer sketch(HostDeviceVector<FeatureType>{}, 2, 1, ctx.Device());
  auto push = [&](std::size_t n) {
    detail::MultiSelect(&ctx, adapter.Value(), {0, n}, NAN, info, 2, &sketch);
  };
  // Check overflow both within one window and when merging two valid windows.
  EXPECT_THAT([&] { push(2); }, GMockThrow("Sum of sketch weights"));
  push(1);
  EXPECT_THAT([&] { push(1); }, GMockThrow("Sum of sketch weights"));

  auto m = GetDMatrixFromData({1, 2}, 2, 1);
  m->Info().weights_.HostVector() = info.weights_.ConstHostVector();
  EXPECT_THAT([&] { DeviceSketch(&ctx, m.get(), 2); }, GMockThrow("Sum of sketch weights"));
  dh::device_vector<float> hess(std::vector<float>{-1.0f, 1.0f});
  auto weighted = [&] {
    return DeviceSketchWithHessian(&ctx, m.get(), 2, dh::ToSpan(hess));
  };
  EXPECT_EQ(weighted().Values().size(), 2);  // Negative Hessians clip to zero.
  hess[1] = 2.0f;
  EXPECT_THAT(weighted, GMockThrow("Sketch weights must be finite"));
}

TEST(GPUQuantile, EmptyPush) {
  auto ctx = MakeCUDACtx(0);
  constexpr size_t kCols = 100, kBins = 256;
  HostDeviceVector<FeatureType> ft;
  SketchContainer sketch(ft, kBins, kCols, ctx.Device());
  dh::caching_device_vector<SketchEntry> entries;
  dh::device_vector<bst_idx_t> cuts_ptr(kCols + 1);
  thrust::fill(cuts_ptr.begin(), cuts_ptr.end(), 0);
  // Push empty
  sketch.PushSummary(&ctx, dh::ToSpan(entries), dh::ToSpan(cuts_ptr), 0);
  ASSERT_EQ(sketch.Data().size(), 0);
}

TEST(GPUQuantile, Prune) {
  constexpr size_t kRows = 64, kCols = 3;
  for (auto n_bins : {8, 16, 80}) {
    auto ctx = MakeCUDACtx(0);
    HostDeviceVector<FeatureType> ft;
    SketchContainer sketch(ft, n_bins, kCols, ctx.Device());
    auto batch = MakeSyntheticBatch(kRows, kCols, 0, false, true, 0);
    sketch.PushSummary(&ctx, dh::ToSpan(batch.entries), dh::ToSpan(batch.columns_ptr), kRows);

    sketch.Prune(&ctx, n_bins);
    ASSERT_LE(sketch.Data().size(), static_cast<std::size_t>(n_bins) * kCols);
    auto h_sketch = CopySketchToHost(sketch.Data(), sketch.ColumnsPtr());
    ValidateSketchInvariants(h_sketch);
  }
}

TEST(GPUQuantile, MergeEmpty) {
  constexpr size_t kRows = 1000, kCols = 100;
  size_t n_bins = 10;
  auto ctx = MakeCUDACtx(0);
  HostDeviceVector<FeatureType> ft;
  SketchContainer sketch_0(ft, n_bins, kCols, ctx.Device());
  auto batch = MakeSyntheticBatch(kRows, kCols, 0, false, false);
  sketch_0.PushSummary(&ctx, dh::ToSpan(batch.entries), dh::ToSpan(batch.columns_ptr), batch.rows);

  auto before = CopySketchToHost(sketch_0.Data(), sketch_0.ColumnsPtr());
  thrust::device_vector<size_t> columns_ptr(kCols + 1);
  // Merge an empty sketch
  sketch_0.Merge(&ctx, dh::ToSpan(columns_ptr), Span<SketchEntry>{});

  auto after = CopySketchToHost(sketch_0.Data(), sketch_0.ColumnsPtr());
  ASSERT_EQ(before.columns_ptr, after.columns_ptr);
  ASSERT_EQ(before.data.size(), after.data.size());
  for (size_t i = 0; i < before.data.size(); ++i) {
    EXPECT_FLOAT_EQ(before.data[i].value, after.data[i].value);
    EXPECT_FLOAT_EQ(before.data[i].rmin, after.data[i].rmin);
    EXPECT_FLOAT_EQ(before.data[i].rmax, after.data[i].rmax);
    EXPECT_FLOAT_EQ(before.data[i].wmin, after.data[i].wmin);
  }
}

TEST(GPUQuantile, MergeBasic) {
  constexpr size_t kRows = 1000, kCols = 100;
  for (auto n_bins : {bst_bin_t{2}, bst_bin_t{16}, static_cast<bst_bin_t>(kRows + 160)}) {
    auto ctx = MakeCUDACtx(0);
    HostDeviceVector<FeatureType> ft;

    SketchContainer sketch_0(ft, n_bins, kCols, ctx.Device());
    auto unweighted_0 = MakeSyntheticBatch(kRows, kCols, 7, false, false, 0);
    auto weighted_0 = MakeSyntheticBatch(kRows, kCols, 11, true, false, 1);
    sketch_0.PushSummary(&ctx, dh::ToSpan(unweighted_0.entries),
                         dh::ToSpan(unweighted_0.columns_ptr), unweighted_0.rows);
    sketch_0.PushSummary(&ctx, dh::ToSpan(weighted_0.entries), dh::ToSpan(weighted_0.columns_ptr),
                         weighted_0.rows);

    SketchContainer sketch_1(ft, n_bins, kCols, ctx.Device());
    auto unweighted_1 = MakeSyntheticBatch(kRows, kCols, 13, false, false, 2);
    auto weighted_1 = MakeSyntheticBatch(kRows, kCols, 17, true, false, 3);
    sketch_1.PushSummary(&ctx, dh::ToSpan(unweighted_1.entries),
                         dh::ToSpan(unweighted_1.columns_ptr), unweighted_1.rows);
    sketch_1.PushSummary(&ctx, dh::ToSpan(weighted_1.entries), dh::ToSpan(weighted_1.columns_ptr),
                         weighted_1.rows);

    size_t size_before_merge = sketch_0.Data().size();
    size_t rhs_size = sketch_1.Data().size();
    sketch_0.Merge(&ctx, sketch_1.ColumnsPtr(), sketch_1.Data());
    auto h_sketch = CopySketchToHost(sketch_0.Data(), sketch_0.ColumnsPtr());
    ValidateSketchInvariants(h_sketch);
    ASSERT_LE(h_sketch.data.size(), rhs_size + size_before_merge);

    // Reverse only the rank bounds within each column to force correction chains.
    // Feature values stay sorted; repair must restore the rank invariants even when
    // a chain spans multiple thread blocks.
    auto entries = h_sketch.data;
    for (std::size_t c = 0; c < kCols; ++c) {
      auto begin = h_sketch.columns_ptr[c];
      auto end = h_sketch.columns_ptr[c + 1];
      for (auto i = begin; i < end; ++i) {
        entries[i].rmin = h_sketch.data[end - 1 - (i - begin)].rmin;
        entries[i].rmax = h_sketch.data[end - 1 - (i - begin)].rmax;
      }
    }
    dh::device_vector<SketchEntry> d_entries{entries};
    SketchContainer repaired(ft, n_bins, kCols, ctx.Device());
    repaired.Merge(&ctx, sketch_0.ColumnsPtr(), dh::ToSpan(d_entries));
    auto corrected = CopySketchToHost(repaired.Data(), repaired.ColumnsPtr());
    ValidateSketchInvariants(corrected);
    ASSERT_EQ(corrected.columns_ptr, h_sketch.columns_ptr);
    ASSERT_EQ(corrected.data.size(), entries.size());
    for (std::size_t i = 0; i < entries.size(); ++i) {
      EXPECT_GE(corrected.data[i].rmin, entries[i].rmin);
      EXPECT_GE(corrected.data[i].rmax, entries[i].rmax);
      EXPECT_EQ(corrected.data[i].wmin, entries[i].wmin);
      EXPECT_EQ(corrected.data[i].value, entries[i].value);
    }
  }
}

TEST(GPUQuantile, MergeDuplicated) {
  size_t n_bins = 256;
  constexpr size_t kRows = 1000, kCols = 100;
  for (float frac = 0.5; frac < 2.5; frac += 0.5) {
    auto ctx = MakeCUDACtx(0);
    HostDeviceVector<FeatureType> ft;
    SketchContainer sketch_0(ft, n_bins, kCols, ctx.Device());
    auto batch_0 = MakeSyntheticBatch(kRows, kCols, 0, false, false);
    sketch_0.PushSummary(&ctx, dh::ToSpan(batch_0.entries), dh::ToSpan(batch_0.columns_ptr),
                         batch_0.rows);

    size_t f_rows = kRows * frac;
    SketchContainer sketch_1(ft, n_bins, kCols, ctx.Device());
    auto batch_1 = MakeSyntheticBatch(f_rows, kCols, 0, false, true);
    sketch_1.PushSummary(&ctx, dh::ToSpan(batch_1.entries), dh::ToSpan(batch_1.columns_ptr),
                         batch_1.rows);

    size_t size_before_merge = sketch_0.Data().size();
    size_t rhs_size = sketch_1.Data().size();
    sketch_0.Merge(&ctx, sketch_1.ColumnsPtr(), sketch_1.Data());
    auto h_sketch = CopySketchToHost(sketch_0.Data(), sketch_0.ColumnsPtr());
    ValidateSketchInvariants(h_sketch);
    ASSERT_LE(h_sketch.data.size(), rhs_size + size_before_merge);
  }
}

TEST(GPUQuantile, MergeCategorical) {
  auto ctx = MakeCUDACtx(0);
  constexpr bst_feature_t kCols = 2;
  bst_bin_t n_bins = 16;

  HostDeviceVector<FeatureType> ft;
  ft.HostVector() = {FeatureType::kCategorical, FeatureType::kNumerical};
  SketchContainer sketch_0(ft, n_bins, kCols, ctx.Device());
  SketchContainer sketch_1(ft, n_bins, kCols, ctx.Device());

  auto batch_0 = MakeDeviceSummary({{0.0f, 0.0f, 1.0f, 2.0f, 2.0f}, {0.1f, 0.2f, 0.4f}});
  auto batch_1 = MakeDeviceSummary({{1.0f, 1.0f, 2.0f, 3.0f, 3.0f}, {0.15f, 0.25f, 0.5f}});

  sketch_0.PushSummary(&ctx, dh::ToSpan(batch_0.entries), dh::ToSpan(batch_0.columns_ptr),
                       batch_0.rows);
  sketch_1.PushSummary(&ctx, dh::ToSpan(batch_1.entries), dh::ToSpan(batch_1.columns_ptr),
                       batch_1.rows);

  sketch_0.Merge(&ctx, sketch_1.ColumnsPtr(), sketch_1.Data());
  auto h_sketch = CopySketchToHost(sketch_0.Data(), sketch_0.ColumnsPtr());
  ValidateSketchInvariants(h_sketch);

  auto cat_column = Span<SketchEntry const>{h_sketch.data}.subspan(h_sketch.columns_ptr[0],
                                                                   h_sketch.columns_ptr[1]);
  ASSERT_EQ(cat_column.size(), 4);
  EXPECT_FLOAT_EQ(cat_column[0].value, 0.0f);
  EXPECT_FLOAT_EQ(cat_column[1].value, 1.0f);
  EXPECT_FLOAT_EQ(cat_column[2].value, 2.0f);
  EXPECT_FLOAT_EQ(cat_column[3].value, 3.0f);
}

TEST(GPUQuantile, MergeSameValue) {
  auto ctx = MakeCUDACtx(0);
  constexpr bst_feature_t kCols = 1;
  bst_bin_t n_bins = 16;

  HostDeviceVector<FeatureType> ft;
  SketchContainer sketch_0(ft, n_bins, kCols, ctx.Device());
  SketchContainer sketch_1(ft, n_bins, kCols, ctx.Device());

  auto batch = MakeDeviceSummary({{0.5f}});
  sketch_0.PushSummary(&ctx, dh::ToSpan(batch.entries), dh::ToSpan(batch.columns_ptr), batch.rows);
  sketch_1.PushSummary(&ctx, dh::ToSpan(batch.entries), dh::ToSpan(batch.columns_ptr), batch.rows);

  sketch_0.Merge(&ctx, sketch_1.ColumnsPtr(), sketch_1.Data());

  auto h_sketch = CopySketchToHost(sketch_0.Data(), sketch_0.ColumnsPtr());
  ValidateSketchInvariants(h_sketch);
  ASSERT_EQ(h_sketch.columns_ptr, (std::vector<bst_idx_t>{0, 1}));
  ASSERT_EQ(h_sketch.data.size(), 1);
  EXPECT_FLOAT_EQ(h_sketch.data.front().value, 0.5f);
  EXPECT_FLOAT_EQ(h_sketch.data.front().rmin, 0.0f);
  EXPECT_FLOAT_EQ(h_sketch.data.front().wmin, 2.0f);
  EXPECT_FLOAT_EQ(h_sketch.data.front().rmax, 2.0f);
}

TEST(GPUQuantile, MergeMatchesCpuCombine) {
  auto ctx = MakeCUDACtx(0);
  constexpr bst_feature_t kCols = 1;
  bst_bin_t n_bins = 16;

  auto lhs = MakeHostSummary({{0.1f, 1.0f}, {0.3f, 2.0f}, {0.5f, 1.0f}});
  auto rhs = MakeHostSummary({{0.3f, 1.5f}, {0.4f, 1.0f}, {0.5f, 0.5f}});

  common::WQSummaryContainer expected;
  expected.Reserve(lhs.Size() + rhs.Size());
  expected.CopyFrom(lhs);
  expected.SetCombine(rhs);

  auto lhs_entries = CopySummaryEntries(lhs);
  auto rhs_entries = CopySummaryEntries(rhs);

  dh::device_vector<SketchEntry> d_lhs{lhs_entries};
  dh::device_vector<SketchEntry> d_rhs{rhs_entries};
  dh::device_vector<size_t> lhs_ptr{0, lhs.Size()};
  dh::device_vector<size_t> rhs_ptr{0, rhs.Size()};

  HostDeviceVector<FeatureType> ft;
  SketchContainer sketch(ft, n_bins, kCols, ctx.Device());
  sketch.Merge(&ctx, dh::ToSpan(lhs_ptr), dh::ToSpan(d_lhs));
  sketch.Merge(&ctx, dh::ToSpan(rhs_ptr), dh::ToSpan(d_rhs));

  auto h_sketch = CopySketchToHost(sketch.Data(), sketch.ColumnsPtr());
  ValidateSketchInvariants(h_sketch);
  ASSERT_EQ(h_sketch.columns_ptr,
            (std::vector<bst_idx_t>{0, static_cast<bst_idx_t>(expected.Size())}));
  auto expected_entries = expected.Entries();
  ASSERT_EQ(h_sketch.data.size(), expected_entries.size());
  for (std::size_t i = 0; i < h_sketch.data.size(); ++i) {
    EXPECT_FLOAT_EQ(h_sketch.data[i].value, expected_entries[i].value);
    EXPECT_FLOAT_EQ(h_sketch.data[i].rmin, expected_entries[i].rmin);
    EXPECT_FLOAT_EQ(h_sketch.data[i].rmax, expected_entries[i].rmax);
    EXPECT_FLOAT_EQ(h_sketch.data[i].wmin, expected_entries[i].wmin);
  }
}

namespace {
void TestSameOnAllWorkers() {
  constexpr size_t kRows = 1000, kCols = 100;
  for (auto n_bins : {bst_bin_t{2}, bst_bin_t{16}, static_cast<bst_bin_t>(kRows + 160)}) {
    for (auto weighted : {false, true}) {
      auto const rank = collective::GetRank();
      auto const device = DeviceOrd::CUDA(GPUIDX);
      Context ctx = MakeCUDACtx(device.ordinal);
      HostDeviceVector<FeatureType> ft({}, device);
      SketchContainer sketch_distributed(ft, n_bins, kCols, device);
      auto batch = MakeSyntheticBatch(kRows, kCols, rank + 29, weighted, false, rank);
      sketch_distributed.PushSummary(&ctx, dh::ToSpan(batch.entries), dh::ToSpan(batch.columns_ptr),
                                     batch.rows);
      sketch_distributed.AllReduce(&ctx);
      auto h_sketch = CopySketchToHost(sketch_distributed.Data(), sketch_distributed.ColumnsPtr());
      ValidateSketchInvariants(h_sketch, true);
      AssertSameSketchOnAllWorkers(h_sketch);
    }
  }
}
}  // anonymous namespace

TEST(GPUQuantile, SameOnAllWorkers) {
#if defined(XGBOOST_USE_NCCL)
  auto n_gpus = curt::AllVisibleGPUs();
  collective::TestDistributedGlobal(n_gpus, [] { TestSameOnAllWorkers(); });
#endif  // defined(XGBOOST_USE_NCCL)
}

TEST(GPUQuantile, Push) {
  constexpr size_t kRows = 100, kBatches = 3;
  auto ctx = MakeCUDACtx(0);
  {
    HostDeviceVector<FeatureType> ft;
    SketchContainer sketch(ft, 128, 1, ctx.Device());
    thrust::device_vector<float> x(
        std::vector<float>{0.3f, 0.3f, 0.3f, 0.3f, 0.5f, 0.5f, 0.5f, 0.5f});
    auto adapter = AdapterFromData(x, x.size(), 1);
    AdapterDeviceSketch(&ctx, adapter.Value(), 128, MetaInfo{}, NAN, &sketch);

    auto h_sketch = CopySketchToHost(sketch.Data(), sketch.ColumnsPtr());
    ValidateSketchInvariants(h_sketch);
    ASSERT_EQ(h_sketch.columns_ptr, (std::vector<bst_idx_t>{0, 2}));
    ASSERT_EQ(h_sketch.data.size(), 2);

    auto v_0 = h_sketch.data[0];
    EXPECT_FLOAT_EQ(v_0.value, 0.3f);
    EXPECT_FLOAT_EQ(v_0.rmin, 0.0f);
    EXPECT_FLOAT_EQ(v_0.wmin, 4.0f);
    EXPECT_FLOAT_EQ(v_0.rmax, 4.0f);

    auto v_1 = h_sketch.data[1];
    EXPECT_FLOAT_EQ(v_1.value, 0.5f);
    EXPECT_FLOAT_EQ(v_1.rmin, 4.0f);
    EXPECT_FLOAT_EQ(v_1.wmin, 4.0f);
    EXPECT_FLOAT_EQ(v_1.rmax, 8.0f);
  }

  for (auto [n_bins, kCols] : {std::pair{128, 1}, std::pair{16, 4}}) {
    HostDeviceVector<FeatureType> ft;
    SketchContainer sketch(ft, n_bins, kCols, ctx.Device());
    for (size_t batch_idx = 0; batch_idx < kBatches; ++batch_idx) {
      auto batch = MakeSyntheticBatch(kRows, kCols, 0, false, true, batch_idx);
      sketch.PushSummary(&ctx, dh::ToSpan(batch.entries), dh::ToSpan(batch.columns_ptr),
                         batch.rows);
      auto rows_seen = kRows * (batch_idx + 1);
      ASSERT_LE(sketch.Data().size(), ExpectedSketchEntriesPerFeature(n_bins, rows_seen) * kCols);
    }

    auto h_sketch = CopySketchToHost(sketch.Data(), sketch.ColumnsPtr());
    ValidateSketchInvariants(h_sketch);
    ASSERT_EQ(h_sketch.columns_ptr.size(), static_cast<std::size_t>(kCols + 1));
    for (size_t i = 0; i < static_cast<std::size_t>(kCols); ++i) {
      ASSERT_LT(h_sketch.columns_ptr[i], h_sketch.columns_ptr[i + 1]);
    }
  }
}
}  // namespace common
}  // namespace xgboost
