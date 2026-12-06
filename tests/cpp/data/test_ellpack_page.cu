/**
 * Copyright 2019-2025, XGBoost contributors
 */
#include <xgboost/base.h>

#include <numeric>  // for iota
#include <utility>
#include <vector>  // for vector

#include "../../../src/common/categorical.h"  // for AsCat
#include "../../../src/common/cuda_stream.h"  // for DefaultStream
#include "../../../src/common/hist_util.h"
#include "../../../src/data/device_adapter.cuh"  // for CupyAdapter
#include "../../../src/data/ellpack_page.cuh"
#include "../../../src/data/ellpack_page.h"    // for CompressedByteT
#include "../../../src/data/gradient_index.h"  // for GHistIndexMatrix
#include "../../../src/tree/param.h"           // for TrainParam
#include "../helpers.h"
#include "../histogram_helpers.h"
#include "gtest/gtest.h"

namespace xgboost {
TEST(EllpackPage, EmptyDMatrix) {
  constexpr int kNRows = 0, kNCols = 0, kMaxBin = 256;
  constexpr float kSparsity = 0;
  auto dmat = RandomDataGenerator(kNRows, kNCols, kSparsity).GenerateDMatrix();
  auto ctx = MakeCUDACtx(0);
  auto& page = *dmat->GetBatches<EllpackPage>(
                        &ctx, BatchParam{kMaxBin, tree::TrainParam::DftSparseThreshold()})
                    .begin();
  auto impl = page.Impl();
  ASSERT_EQ(impl->info.row_stride, 0);
  ASSERT_EQ(impl->Cuts().TotalBins(), 0);
  ASSERT_EQ(impl->gidx_buffer.size(), 8);
}

TEST(EllpackPage, BuildGidxDense) {
  bst_idx_t n_samples = 16, n_features = 8;
  auto ctx = MakeCUDACtx(0);
  auto page = BuildEllpackPage(&ctx, n_samples, n_features);

  ASSERT_EQ(page->info.row_stride, n_features);

  std::vector<uint32_t> solution = {
    0, 3, 8,  9, 14, 17, 20, 21,
    0, 4, 7, 10, 14, 16, 19, 22,
    1, 3, 7, 11, 14, 15, 19, 21,
    2, 3, 7,  9, 13, 16, 20, 22,
    2, 3, 6,  9, 12, 16, 20, 21,
    1, 5, 6, 10, 13, 16, 20, 21,
    2, 5, 8,  9, 13, 17, 19, 22,
    2, 4, 6, 10, 14, 17, 19, 21,
    2, 5, 7,  9, 13, 16, 19, 22,
    0, 3, 8, 10, 12, 16, 19, 22,
    1, 3, 7, 10, 13, 16, 19, 21,
    1, 3, 8, 10, 13, 17, 20, 22,
    2, 4, 6,  9, 14, 15, 19, 22,
    1, 4, 6,  9, 13, 16, 19, 21,
    2, 4, 8, 10, 14, 15, 19, 22,
    1, 4, 7, 10, 14, 16, 19, 21,
  };

  page->VisitOnHost(&ctx, [&](auto&& h_accessor) {
    for (size_t i = 0; i < n_samples * n_features; ++i) {
      auto fidx = i % n_features;
      ASSERT_EQ(solution[i],
                h_accessor.GetSymbol(i / n_features, fidx) + h_accessor.feature_segments[fidx]);
      ASSERT_EQ(page->NumSymbols(), h_accessor.NullValue());
    }
  });
  ASSERT_EQ(page->NumSymbols(), 3);
  ASSERT_EQ(page->NumNonMissing(&ctx, {}), n_samples * n_features);
}

TEST(EllpackPage, BuildGidxSparse) {
  int constexpr kNRows = 16, kNCols = 8;
  auto ctx = MakeCUDACtx(0);
  auto page = BuildEllpackPage(&ctx, kNRows, kNCols, 0.9f);

  ASSERT_EQ(page->info.row_stride, 3);

  // row_stride = 3, 16 rows, 48 entries for ELLPack
  std::vector<uint32_t> solution = {
    15, 24, 24,  0, 24, 24, 24, 24, 24, 24, 24, 24, 20, 24, 24, 24,
    24, 24, 24, 24, 24,  5, 24, 24,  0, 16, 24, 15, 24, 24, 24, 24,
    24,  7, 14, 16,  4, 24, 24, 24, 24, 24,  9, 24, 24,  1, 24, 24
  };
  page->VisitOnHost(&ctx, [&](auto&& h_acc) {
    for (size_t i = 0; i < kNRows * page->info.row_stride; ++i) {
      ASSERT_EQ(solution[i], h_acc.GetSymbol(i / h_acc.row_stride, i % h_acc.row_stride));
    }
  });
}

TEST(EllpackPage, FromCategoricalBasic) {
  using common::AsCat;
  size_t constexpr kRows = 1000, kCats = 13, kCols = 1;
  int32_t max_bins = 8;
  auto x = GenerateRandomCategoricalSingleColumn(kRows, kCats);
  auto m = GetDMatrixFromData(x, kRows, 1);
  auto& h_ft = m->Info().feature_types.HostVector();
  h_ft.resize(kCols, FeatureType::kCategorical);

  auto ctx = MakeCUDACtx(0);
  auto p = BatchParam{max_bins, tree::TrainParam::DftSparseThreshold()};
  auto ellpack = EllpackPage(&ctx, m.get(), p);

  auto x_copy = x;
  std::sort(x_copy.begin(), x_copy.end());
  auto n_uniques = std::unique(x_copy.begin(), x_copy.end()) - x_copy.begin();
  ASSERT_EQ(n_uniques, kCats);

  ellpack.Impl()->Visit(&ctx, {}, [&](auto&& accessor) {
    ASSERT_EQ(kCats, accessor.NumBins());
    std::vector<uint32_t> h_cuts_ptr(accessor.NumFeatures() + 1);
    dh::safe_cuda(cudaMemcpyAsync(h_cuts_ptr.data(), accessor.feature_segments,
                                  sizeof(bst_feature_t) * h_cuts_ptr.size(), cudaMemcpyDefault));
    std::vector<float> h_cuts_values(accessor.gidx_fvalue_map.size());
    dh::CopyDeviceSpanToVector(&h_cuts_values, accessor.gidx_fvalue_map);
    ASSERT_EQ(h_cuts_ptr.size(), 2);
    ASSERT_EQ(h_cuts_values.size(), kCats);

    ellpack.Impl()->VisitOnHost(&ctx, [&](auto&& h_accessor) {
      for (size_t i = 0; i < x.size(); ++i) {
        auto bin = h_accessor.GetSymbol(i, 0);
        auto bin_value = h_cuts_values.at(bin);
        ASSERT_EQ(AsCat(x[i]), AsCat(bin_value));
      }
    });
  });
}

TEST(EllpackPage, FromCategoricalMissing) {
  auto ctx = MakeCUDACtx(0);

  std::shared_ptr<common::HistogramCuts> cuts;
  auto nan = std::numeric_limits<float>::quiet_NaN();
  // 2 rows and 3 columns. The second column is nan, row_stride is 2.
  std::vector<float> data{{0.1, nan, 1, 0.2, nan, 0}};
  auto p_fmat = GetDMatrixFromData(data, 2, 3);
  p_fmat->Info().feature_types.HostVector() = {FeatureType::kNumerical, FeatureType::kNumerical,
                                               FeatureType::kCategorical};
  p_fmat->Info().feature_types.SetDevice(ctx.Device());

  auto p = BatchParam{256, tree::TrainParam::DftSparseThreshold()};
  for (auto const& page : p_fmat->GetBatches<GHistIndexMatrix>(&ctx, p)) {
    cuts = std::make_shared<common::HistogramCuts>(page.Cuts());
  }
  cuts->SetDevice(ctx.Device());
  for (auto const& page : p_fmat->GetBatches<EllpackPage>(&ctx, p)) {
    page.Impl()->VisitOnHost(&ctx, [&](auto&& h_acc) {
      ASSERT_EQ(h_acc.n_rows, 2);
      ASSERT_EQ(cuts->NumFeatures(), 3);
      ASSERT_EQ(h_acc.row_stride, 2);
      ASSERT_EQ(h_acc.GetSymbol(0, 0), 0);
      ASSERT_EQ(h_acc.GetSymbol(0, 1), 4);  // cat 1
      ASSERT_EQ(h_acc.GetSymbol(1, 0), 1);
      ASSERT_EQ(h_acc.GetSymbol(1, 1), 3);  // cat 0
    });
  }
}

template <typename Accessor>
struct ReadRowFunction {
  Accessor matrix;
  std::size_t row;
  bst_float* row_data_d;
  ReadRowFunction(Accessor matrix, std::size_t row, bst_float* row_data_d)
      : matrix(std::move(matrix)), row(row), row_data_d(row_data_d) {}

  __device__ void operator()(size_t col) {
    auto value = matrix.GetFvalue(row, col);
    if (isnan(value)) {
      value = -1;
    }
    row_data_d[col] = value;
  }
};

TEST(EllpackPage, WordReader) {
  std::vector<std::uint32_t> words(16);
  std::iota(words.begin(), words.end(), 1u);
  auto bytes = reinterpret_cast<common::CompressedByteT const*>(words.data());

  EllpackWordReader reader{bytes};
  for (std::size_t i = 0; i < words.size(); ++i) {
    ASSERT_EQ(reader.Word(i), words[i]);
  }
  // Split at every word, including an empty first or second part.
  for (std::size_t n0 = 0; n0 <= words.size(); ++n0) {
    std::vector<std::uint32_t> first(words.cbegin(), words.cbegin() + n0);
    std::vector<std::uint32_t> second(words.cbegin() + n0, words.cend());
    DoubleEllpackWordReader split{reinterpret_cast<common::CompressedByteT const*>(first.data()),
                                  first.size() * sizeof(std::uint32_t),
                                  reinterpret_cast<common::CompressedByteT const*>(second.data())};
    for (std::size_t i = 0; i < words.size(); ++i) {
      ASSERT_EQ(split.Word(i), words[i]);
    }
  }
}

TEST(EllpackPage, Copy) {
  constexpr size_t kRows = 1024;
  constexpr size_t kCols = 16;

  // Create a DMatrix with multiple batches.
  auto dmat =
      RandomDataGenerator{kRows, kCols, 0.0f}.Batches(4).GenerateSparsePageDMatrix("temp", true);
  auto ctx = MakeCUDACtx(0);
  auto param = BatchParam{256, tree::TrainParam::DftSparseThreshold()};
  auto page = (*dmat->GetBatches<EllpackPage>(&ctx, param).begin()).Impl();

  // Create an empty result page.
  EllpackPageImpl result(&ctx, page->CutsShared(), page->is_dense, page->info.row_stride, kRows);

  // Copy batch pages into the result page.
  size_t offset = 0;
  for (auto& batch : dmat->GetBatches<EllpackPage>(&ctx, param)) {
    size_t num_elements = result.Copy(&ctx, batch.Impl(), offset);
    offset += num_elements;
  }

  size_t current_row = 0;
  thrust::device_vector<bst_float> row_d(kCols);
  thrust::device_vector<bst_float> row_result_d(kCols);
  std::vector<bst_float> row(kCols);
  std::vector<bst_float> row_result(kCols);
  for (auto& page : dmat->GetBatches<EllpackPage>(&ctx, param)) {
    auto impl = page.Impl();
    EXPECT_EQ(impl->base_rowid, current_row);

    for (size_t i = 0; i < impl->Size(); i++) {
      impl->Visit(&ctx, {}, [&](auto&& acc) {
        dh::LaunchN(kCols, ReadRowFunction(acc, current_row, row_d.data().get()));
      });
      thrust::copy(row_d.begin(), row_d.end(), row.begin());
      result.Visit(&ctx, {}, [&](auto&& acc) {
        dh::LaunchN(kCols, ReadRowFunction(acc, current_row, row_result_d.data().get()));
      });
      thrust::copy(row_result_d.begin(), row_result_d.end(), row_result.begin());

      EXPECT_EQ(row, row_result);
      current_row++;
    }
  }
}

namespace {
template <typename Accessor>
struct ReadBinFunction {
  Accessor matrix;
  bst_feature_t n_features;
  bst_bin_t* bins;

  __device__ void operator()(std::size_t i) {
    bins[i] = matrix.template GetBinIndex<false>(i / n_features, i % n_features);
  }
};

// Features with different numbers of bins are stored with different symbol widths.
class EllpackFeatureWidths : public ::testing::TestWithParam<bool> {
 public:
  void Run(bool with_missing) const {
    bst_idx_t n_samples = 2048;
    // The number of distinct values of each feature.
    std::vector<std::uint32_t> n_values{1,    2, 3,   5,  17,  100, 300, 600,
                                        1000, 3, 257, 64, 130, 9,   2,   511};
    auto n_features = static_cast<bst_feature_t>(n_values.size());
    std::vector<float> data(n_samples * n_features);
    for (bst_idx_t ridx = 0; ridx < n_samples; ++ridx) {
      for (bst_feature_t fidx = 0; fidx < n_features; ++fidx) {
        data[ridx * n_features + fidx] = static_cast<float>((ridx * 7919 + fidx) % n_values[fidx]);
      }
      if (with_missing && ridx != 0) {  // keep the first sample full.
        data[ridx * n_features + ridx % n_features] = std::numeric_limits<float>::quiet_NaN();
      }
    }
    auto p_fmat = GetDMatrixFromData(data, n_samples, n_features);
    auto ctx = MakeCUDACtx(0);
    auto param = BatchParam{1024, tree::TrainParam::DftSparseThreshold()};

    for (auto const& page : p_fmat->GetBatches<EllpackPage>(&ctx, param)) {
      auto impl = page.Impl();
      ASSERT_EQ(impl->IsDense(), !with_missing);
      ASSERT_TRUE(impl->IsDenseCompressed());
      auto const& cuts = impl->Cuts();
      // The rows follow each other bit by bit, with a padding word after the last one.
      auto row_bits = impl->Layout()->row_bits;
      ASSERT_NE(row_bits % 32, 0);
      // Fewer bits than with the 10 bits of the widest feature for every feature.
      ASSERT_LT(row_bits, n_features * 10);
      ASSERT_EQ(impl->gidx_buffer.size_bytes(),
                (common::DivRoundUp(n_samples * row_bits, 32) + 1) * sizeof(std::uint32_t));

      impl->VisitOnHost(&ctx, [&](auto&& h_acc) {
        for (bst_idx_t ridx = 0; ridx < n_samples; ++ridx) {
          for (bst_feature_t fidx = 0; fidx < n_features; ++fidx) {
            auto value = data[ridx * n_features + fidx];
            auto symbol = h_acc.GetSymbol(ridx, fidx);
            if (std::isnan(value)) {
              ASSERT_EQ(symbol, h_acc.NullValue());
            } else {
              ASSERT_EQ(symbol + cuts.Ptrs()[fidx], cuts.SearchBin(value, fidx));
            }
          }
        }
      });
      ASSERT_EQ(impl->NumNonMissing(&ctx, {}),
                n_samples * n_features - (with_missing ? n_samples - 1 : 0));

      // The device accessor reads the same bins.
      dh::device_vector<bst_bin_t> d_bins(n_samples * n_features);
      auto s_bins = dh::ToSpan(d_bins);
      impl->Visit(&ctx, {}, [&](auto&& d_acc) {
        using Accessor = std::decay_t<decltype(d_acc)>;
        dh::LaunchN(s_bins.size(), ReadBinFunction<Accessor>{d_acc, n_features, s_bins.data()});
      });
      std::vector<bst_bin_t> h_bins(d_bins.size());
      thrust::copy(d_bins.cbegin(), d_bins.cend(), h_bins.begin());
      for (std::size_t i = 0; i < h_bins.size(); ++i) {
        auto expected = std::isnan(data[i]) ? -1 : cuts.SearchBin(data[i], i % n_features);
        ASSERT_EQ(h_bins[i], expected);
      }
    }
  }
};

TEST_P(EllpackFeatureWidths, Basic) { this->Run(this->GetParam()); }

INSTANTIATE_TEST_SUITE_P(EllpackPage, EllpackFeatureWidths, ::testing::Bool());

TEST(EllpackPage, Layout) {
  using Vec = std::vector<std::uint32_t>;
  // Check the layout given the number of bins of each feature.
  auto check = [](Vec const& n_bins, bool is_dense, Vec const& bits, Vec const& offsets,
                  std::uint32_t row_bits) {
    auto n_features = static_cast<bst_feature_t>(n_bins.size());
    common::HistogramCuts cuts{n_features};
    auto& ptrs = cuts.cut_ptrs_.HostVector();
    ptrs = {0};
    for (auto n : n_bins) {
      ptrs.push_back(ptrs.back() + n);
    }
    // The sparse layout, every entry of the padded row has the width of the bins of all
    // features and the missing value.
    auto sparse = MakeEllpackLayout(cuts, n_features - 1, false);
    std::uint32_t n_bits = 0;
    while ((std::uint64_t{1} << n_bits) < ptrs.back() + std::uint64_t{1}) {
      ++n_bits;
    }
    ASSERT_EQ(sparse->fields.size(), n_features - 1);
    ASSERT_EQ(sparse->row_bits, n_bits * (n_features - 1));
    for (bst_feature_t i = 0; i < n_features - 1; ++i) {
      ASSERT_EQ(sparse->fields[i].first_bin, 0);
      ASSERT_EQ(sparse->fields[i].mask, (std::uint64_t{1} << n_bits) - 1);
      ASSERT_EQ(sparse->fields[i].offset, i * n_bits);
    }

    auto layout = MakeEllpackLayout(cuts, n_features, is_dense);
    ASSERT_TRUE(layout);
    auto const& fields = layout->fields;
    ASSERT_EQ(fields.size(), n_features);
    for (bst_feature_t fidx = 0; fidx < n_features; ++fidx) {
      ASSERT_EQ(fields[fidx].first_bin, ptrs[fidx]);
      ASSERT_EQ(fields[fidx].mask, (std::uint64_t{1} << bits[fidx]) - 1) << fidx;
      ASSERT_EQ(fields[fidx].offset, offsets[fidx]) << fidx;
      // Every bit of the symbol is inside the row.
      ASSERT_LE(fields[fidx].offset + bits[fidx], layout->row_bits);
      // Two words are read if and only if the symbol continues into the next word in some
      // row, the positions within a word repeat after at most 32 rows.
      bool continues = false;
      for (std::uint64_t ridx = 0; ridx < 32; ++ridx) {
        auto shift = (ridx * layout->row_bits + fields[fidx].offset) % 32;
        continues = continues || shift + bits[fidx] > 32;
      }
      ASSERT_EQ(fields[fidx].two_words != 0, continues) << fidx;
    }
    ASSERT_EQ(layout->row_bits, row_bits);
  };

  Vec n_bins{65536, 65536, 1, 255, 256, 3, 1, 1u << 20, 4096, 1};
  // The widest symbols come first. Without missing values, a feature with a single bin takes
  // no bits and reads the first bits of the row.
  check(n_bins, true, {16, 16, 0, 8, 8, 2, 0, 20, 12, 0}, {20, 36, 0, 64, 72, 80, 0, 0, 52, 0}, 82);
  // One more symbol for the missing value.
  check(n_bins, false, {17, 17, 1, 8, 9, 2, 1, 21, 13, 1}, {21, 38, 87, 77, 68, 85, 88, 0, 55, 89},
        90);
  check({2, 256, 16, 65536, 256, 4, 2}, true, {1, 8, 4, 16, 8, 2, 1}, {38, 16, 32, 0, 24, 36, 39},
        40);
  // A feature without bits after the last bit of the row.
  check({65536, 65536, 1}, true, {16, 16, 0}, {0, 16, 0}, 32);
  // A row without bits.
  check({1, 1}, true, {0, 0}, {0, 0}, 0);
  // Rows of whole bytes, not of whole words.
  check({256, 256, 256, 256, 256}, true, {8, 8, 8, 8, 8}, {0, 8, 16, 24, 32}, 40);
  check({256, 16, 16, 256, 4, 4, 4, 4}, true, {8, 4, 4, 8, 2, 2, 2, 2},
        {0, 16, 20, 8, 24, 26, 28, 30}, 32);
  check({256, 16, 256, 4096}, true, {8, 4, 8, 12}, {12, 28, 20, 0}, 32);
}

// Test for treating sparse ellpack as a dense
class CompressedDense : public ::testing::TestWithParam<std::size_t> {
  auto InitSparsePage(std::size_t null_column) const {
    bst_idx_t n_samples = 16, n_features = 8;
    std::vector<float> data(n_samples * n_features);

    std::iota(data.begin(), data.end(), 0.0f);
    for (std::size_t i = 0; i < data.size(); i += n_features) {
      data[i + null_column] = std::numeric_limits<float>::quiet_NaN();
    }
    data[null_column] = null_column;  // keep the first sample full.
    auto p_fmat = GetDMatrixFromData(data, n_samples, n_features);
    return p_fmat;
  }

  void CheckBasic(Context const* ctx, BatchParam batch, std::size_t null_column,
                  EllpackPageImpl const& impl) {
    ASSERT_FALSE(impl.IsDense());
    ASSERT_TRUE(impl.IsDenseCompressed());
    ASSERT_EQ(impl.NumSymbols(), batch.max_bin + 1);

    std::vector<common::CompressedByteT> h_gidx;
    impl.VisitOnHost(ctx, [&](auto&& h_acc) {
      ASSERT_EQ(h_acc.row_stride, h_acc.NumFeatures());
      ASSERT_EQ(h_acc.NullValue(), batch.max_bin);
      for (std::size_t i = 0; i < h_acc.row_stride * h_acc.n_rows; ++i) {
        auto [m, n] = linalg::UnravelIndex(i, h_acc.n_rows, h_acc.row_stride);
        if (n == null_column && m != 0) {
          ASSERT_EQ(h_acc.GetSymbol(m, n), h_acc.NullValue());
        } else {
          ASSERT_EQ(h_acc.GetSymbol(m, n), m);
        }
      }
    });
  }

 public:
  void CheckFromSparsePage(std::size_t null_column) {
    auto p_fmat = this->InitSparsePage(null_column);
    auto ctx = MakeCUDACtx(0);
    auto batch = BatchParam{static_cast<bst_bin_t>(p_fmat->Info().num_row_),
                            std::numeric_limits<float>::quiet_NaN()};

    for (auto const& ellpack : p_fmat->GetBatches<EllpackPage>(&ctx, batch)) {
      auto impl = ellpack.Impl();
      this->CheckBasic(&ctx, batch, null_column, *impl);
    }
  }

  void CheckFromAdapter(std::size_t null_column) {
    bst_idx_t n_samples = 16, n_features = 8;

    auto ctx = MakeCUDACtx(0);
    HostDeviceVector<float> data(n_samples * n_features, 0.0f, ctx.Device());
    auto& h_data = data.HostVector();
    std::iota(h_data.begin(), h_data.end(), 0.0f);
    for (std::size_t i = 0; i < h_data.size(); i += n_features) {
      h_data[i + null_column] = std::numeric_limits<float>::quiet_NaN();
    }
    h_data[null_column] = null_column;  // Keep the first sample full.
    auto p_fmat = GetDMatrixFromData(h_data, n_samples, n_features);

    data.ConstDeviceSpan();  // Pull to device
    auto arri = GetArrayInterface(&data, n_samples, n_features);
    auto sarri = Json::Dump(arri);
    data::CupyAdapter adapter{StringView{sarri}};

    Context cpu_ctx;
    auto batch = BatchParam{static_cast<bst_bin_t>(p_fmat->Info().num_row_), 0.8};

    std::shared_ptr<common::HistogramCuts> cuts;
    for (auto const& page : p_fmat->GetBatches<GHistIndexMatrix>(&cpu_ctx, batch)) {
      cuts = std::make_shared<common::HistogramCuts>(page.Cuts());
    }
    dh::device_vector<bst_idx_t> row_counts(n_samples, n_features - 1);
    row_counts[0] = n_features;
    auto d_row_counts = dh::ToSpan(row_counts);
    ASSERT_EQ(adapter.NumColumns(), n_features);
    auto impl =
        EllpackPageImpl{&ctx,       adapter.Value(), std::numeric_limits<float>::quiet_NaN(),
                        false,      d_row_counts,    {},
                        n_features, n_samples,       cuts};
    this->CheckBasic(&ctx, batch, null_column, impl);
    curt::DefaultStream().Sync();
  }

  void CheckFromToGHist(std::size_t null_column) {
    Context cpu_ctx;
    auto ctx = MakeCUDACtx(0);
    std::vector<std::uint8_t> orig;
    {
      // Test from GHist
      auto p_fmat = this->InitSparsePage(null_column);
      auto batch = BatchParam{static_cast<bst_bin_t>(p_fmat->Info().num_row_), 0.8};
      for (auto const& page : p_fmat->GetBatches<GHistIndexMatrix>(&cpu_ctx, batch)) {
        orig = {page.data.cbegin(), page.data.cend()};
        auto impl = EllpackPageImpl{&ctx, page, {}};
        this->CheckBasic(&ctx, batch, null_column, impl);
      }
    }

    {
      // Test to GHist
      auto p_fmat = this->InitSparsePage(null_column);
      auto batch = BatchParam{static_cast<bst_bin_t>(p_fmat->Info().num_row_), 0.8};
      for (auto const& page : p_fmat->GetBatches<EllpackPage>(&ctx, batch)) {
        auto gidx = GHistIndexMatrix{&ctx, p_fmat->Info(), page, batch};
        ASSERT_EQ(gidx.Size(), p_fmat->Info().num_row_);
        for (std::size_t ridx = 0; ridx < gidx.Size(); ++ridx) {
          auto rbegin = gidx.row_ptr[ridx];
          auto rend = gidx.row_ptr[ridx + 1];
          if (ridx == 0) {
            ASSERT_EQ(rend - rbegin, p_fmat->Info().num_col_);
          } else {
            ASSERT_EQ(rend - rbegin, p_fmat->Info().num_col_ - 1);
          }
        }
        // GHist can't compress a dataset with missing values
        ASSERT_FALSE(gidx.index.Offset());
        ASSERT_TRUE(std::equal(gidx.data.cbegin(), gidx.data.cend(), orig.cbegin()));
      }
    }
  }
};

TEST_P(CompressedDense, FromSparsePage) { this->CheckFromSparsePage(this->GetParam()); }

TEST_P(CompressedDense, FromAdapter) { this->CheckFromAdapter(this->GetParam()); }

TEST_P(CompressedDense, FromToGHist) { this->CheckFromToGHist(this->GetParam()); }
}  // anonymous namespace

INSTANTIATE_TEST_SUITE_P(EllpackPage, CompressedDense, testing::Values(0ul, 1ul, 7ul));

namespace {
class SparseEllpack : public testing::TestWithParam<float> {
 protected:
  void TestFromGHistIndex(float sparsity) const {
    // Only testing with small sample size as the cuts might be different between host and
    // device.
    size_t n_samples{128}, n_features{13};
    Context ctx;
    Context gpu_ctx{MakeCUDACtx(0)};
    auto Xy = RandomDataGenerator{n_samples, n_features, sparsity}.GenerateDMatrix(true);
    std::unique_ptr<EllpackPageImpl> from_ghist;
    ASSERT_TRUE(Xy->SingleColBlock());

    for (auto const& page : Xy->GetBatches<GHistIndexMatrix>(&ctx, BatchParam{17, 0.6})) {
      from_ghist.reset(new EllpackPageImpl{&gpu_ctx, page, {}});
    }

    for (auto const& page : Xy->GetBatches<EllpackPage>(
             &gpu_ctx, BatchParam{17, tree::TrainParam::DftSparseThreshold()})) {
      auto from_sparse_page = page.Impl();
      ASSERT_EQ(from_sparse_page->is_dense, from_ghist->is_dense);
      ASSERT_EQ(from_sparse_page->base_rowid, 0);
      ASSERT_EQ(from_sparse_page->base_rowid, from_ghist->base_rowid);
      ASSERT_EQ(from_sparse_page->n_rows, from_ghist->n_rows);
      ASSERT_EQ(from_sparse_page->gidx_buffer.size(), from_ghist->gidx_buffer.size());
      ASSERT_EQ(from_sparse_page->NumSymbols(), from_ghist->NumSymbols());
      std::vector<common::CompressedByteT> h_gidx_from_sparse, h_gidx_from_ghist;
      auto from_ghist_acc = from_ghist->GetHostEllpack(&gpu_ctx, &h_gidx_from_ghist);
      auto from_sparse_acc = from_sparse_page->GetHostEllpack(&gpu_ctx, &h_gidx_from_sparse);
      std::visit(
          [&](auto&& from_ghist_acc, auto&& from_sparse_acc) {
            auto row_stride = from_ghist->info.row_stride;
            for (size_t i = 0; i < from_ghist->n_rows * row_stride; ++i) {
              ASSERT_EQ(from_ghist_acc.GetSymbol(i / row_stride, i % row_stride),
                        from_sparse_acc.GetSymbol(i / row_stride, i % row_stride));
            }
          },
          from_ghist_acc, from_sparse_acc);
    }
  }

  void TestNumNonMissing(float sparsity) const {
    size_t n_samples{1024}, n_features{13};
    auto ctx = MakeCUDACtx(0);
    auto p_fmat = RandomDataGenerator{n_samples, n_features, sparsity}.GenerateDMatrix(true);
    auto nnz = p_fmat->Info().num_nonzero_;
    for (auto const& page : p_fmat->GetBatches<EllpackPage>(
             &ctx, BatchParam{17, tree::TrainParam::DftSparseThreshold()})) {
      auto ellpack_nnz =
          page.Impl()->NumNonMissing(&ctx, p_fmat->Info().feature_types.ConstDeviceSpan());
      ASSERT_EQ(nnz, ellpack_nnz);
    }
  }
};
}  // namespace

TEST_P(SparseEllpack, FromGHistIndex) { this->TestFromGHistIndex(GetParam()); }

TEST_P(SparseEllpack, NumNonMissing) { this->TestNumNonMissing(this->GetParam()); }

INSTANTIATE_TEST_SUITE_P(EllpackPage, SparseEllpack, ::testing::Values(.0f, .2f, .4f, .8f));

TEST(EllpackPage, IsDense) {
  auto test = [](float sparsity) {
    auto p_fmat = RandomDataGenerator{64, 16, sparsity}.GenerateDMatrix();
    auto p = BatchParam{16, tree::TrainParam::DftSparseThreshold()};
    auto ctx = MakeCUDACtx(0);
    for (auto const& page : p_fmat->GetBatches<EllpackPage>(&ctx, p)) {
      page.Impl()->Visit(&ctx, {}, [&](auto&& d_acc) {
        if (sparsity == 0.0) {
          ASSERT_EQ(d_acc.IsDense(), page.Impl()->IsDense());
          ASSERT_TRUE(d_acc.IsDense());
          ASSERT_EQ(p.max_bin, d_acc.NullValue());
        } else {
          ASSERT_FALSE(d_acc.IsDense());
          ASSERT_EQ(p.max_bin * p_fmat->Info().num_col_, d_acc.NullValue());
        }
      });

      page.Impl()->VisitOnHost(&ctx, [&](auto&& h_acc) {
        if (sparsity == 0.0) {
          ASSERT_TRUE(h_acc.IsDense());
        } else {
          ASSERT_FALSE(h_acc.IsDense());
        }
      });
    }
  };
  test(0.0);
  test(0.5);
}
}  // namespace xgboost
