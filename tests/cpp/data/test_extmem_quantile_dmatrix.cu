/**
 * Copyright 2024-2026, XGBoost Contributors
 */
#include <gtest/gtest.h>
#include <xgboost/data.h>  // for BatchParam

#include <algorithm>  // for minmax_element
#include <tuple>      // for tuple
#include <vector>     // for vector

#include "../../../src/common/common.h"        // for DivRoundUp
#include "../../../src/data/batch_utils.h"     // for AutoHostRatio
#include "../../../src/data/ellpack_page.cuh"  // for EllpackPageImpl
#include "../helpers.h"                        // for RandomDataGenerator, GMockThrow
#include "test_extmem_quantile_dmatrix.h"      // for TestExtMemQdmBasic

namespace xgboost::data {
auto AssertEllpackEq(Context const* ctx, EllpackPageImpl const* lhs, EllpackPageImpl const* rhs) {
  ASSERT_EQ(lhs->n_rows, rhs->n_rows);
  ASSERT_EQ(lhs->info.row_stride, rhs->info.row_stride);
  ASSERT_EQ(lhs->info.n_symbols, rhs->info.n_symbols);
  ASSERT_EQ(lhs->gidx_buffer.size(), rhs->gidx_buffer.size());

  ASSERT_EQ(lhs->Cuts().Values(), rhs->Cuts().Values());
  ASSERT_EQ(lhs->Cuts().Ptrs(), rhs->Cuts().Ptrs());

  std::vector<common::CompressedByteT> h_buf, d_buf;
  auto h_acc = lhs->GetHostEllpack(ctx, &h_buf);
  auto d_acc = rhs->GetHostEllpack(ctx, &d_buf);
  std::visit(
      [&](auto&& h_acc, auto&& d_acc) {
        for (std::size_t i = 0; i < h_acc.n_rows * h_acc.row_stride; ++i) {
          ASSERT_EQ(h_acc.GetSymbol(i / h_acc.row_stride, i % h_acc.row_stride),
                    d_acc.GetSymbol(i / d_acc.row_stride, i % d_acc.row_stride));
        }
      },
      h_acc, d_acc);
}

class ExtMemQuantileDMatrixGpu : public ::testing::TestWithParam<std::tuple<float, bool>> {
 public:
  void Run(float sparsity, bool on_host) {
    auto equal = [](Context const* ctx, EllpackPage const& orig, EllpackPage const& sparse) {
      AssertEllpackEq(ctx, orig.Impl(), sparse.Impl());
    };
    auto no_missing = [](EllpackPage const& page) {
      return page.Impl()->IsDense();
    };

    auto ctx = MakeCUDACtx(0);
    TestExtMemQdmBasic<EllpackPage>(&ctx, on_host, sparsity, equal, no_missing);
  }
};

TEST_P(ExtMemQuantileDMatrixGpu, Basic) {
  auto [sparsity, on_host] = this->GetParam();
  this->Run(sparsity, on_host);
}

INSTANTIATE_TEST_SUITE_P(ExtMemQuantileDMatrix, ExtMemQuantileDMatrixGpu,
                         ::testing::Combine(::testing::Values(0.0f, 0.2f, 0.4f, 0.8f),
                                            ::testing::Bool()));

class EllpackHostCacheTest
    : public ::testing::TestWithParam<std::tuple<double, bool, float, bst_idx_t>> {
 public:
  static constexpr bst_idx_t NumSamples() { return 8192; }
  static constexpr bst_idx_t NumFeatures() { return 4; }
  static constexpr bst_bin_t NumBins() { return 256; }
  // Assumes dense
  static constexpr bst_idx_t NumBytes() { return NumFeatures() * NumSamples(); }

  void Run(float sparsity, bool is_concat, float cache_host_ratio, bst_idx_t n_batches) const {
    auto ctx = MakeCUDACtx(0);
    auto param = BatchParam{NumBins(), tree::TrainParam::DftSparseThreshold()};
    auto p_fmat = RandomDataGenerator{NumSamples(), NumFeatures(), sparsity}
                      .Device(ctx.Device())
                      .GenerateDMatrix();
    bst_idx_t min_page_cache_bytes = ::xgboost::cuda_impl::MatchingPageBytes();
    if (is_concat) {
      min_page_cache_bytes =
          p_fmat->GetBatches<EllpackPage>(&ctx, param).begin().Page()->Impl()->MemCostBytes() / 3;
    }

    // Use the same quantile cuts so the bin indices can be compared.
    auto p_ext_fmat = RandomDataGenerator{NumSamples(), NumFeatures(), sparsity}
                          .Batches(n_batches)
                          .Bins(param.max_bin)
                          .Device(ctx.Device())
                          .OnHost(true)
                          .MinPageCacheBytes(min_page_cache_bytes)
                          .CacheHostRatio(cache_host_ratio)
                          .Ref(p_fmat)
                          .GenerateExtMemQuantileDMatrix("temp", true);
    if (!is_concat) {
      ASSERT_EQ(p_ext_fmat->NumBatches(), n_batches);
    } else {
      ASSERT_EQ(p_ext_fmat->NumBatches(), n_batches == 4 ? 2 : 3);
    }
    ASSERT_EQ(p_fmat->Info().num_row_, p_ext_fmat->Info().num_row_);
    auto batch_ptr = p_ext_fmat->BatchPtr();
    ASSERT_EQ(batch_ptr.front(), 0);
    ASSERT_EQ(batch_ptr.back(), p_ext_fmat->Info().num_row_);
    ASSERT_EQ(batch_ptr.size(), static_cast<std::size_t>(p_ext_fmat->NumBatches()) + 1);
    if (is_concat) {
      std::vector<bst_idx_t> sizes;
      for (std::size_t i = 1; i < batch_ptr.size(); ++i) {
        sizes.push_back(batch_ptr[i] - batch_ptr[i - 1]);
      }
      auto [smallest, largest] = std::minmax_element(sizes.cbegin(), sizes.cend());
      // Balancing is limited by the size of an input batch.
      ASSERT_LE(*largest - *smallest, common::DivRoundUp(NumSamples(), n_batches));
    }
    for (auto const& page_s : p_fmat->GetBatches<EllpackPage>(&ctx, param)) {
      auto impl_s = page_s.Impl();
      auto cuts_s = impl_s->CutsShared();
      auto new_impl = std::make_unique<EllpackPageImpl>(&ctx, cuts_s, sparsity == 0.0,
                                                        impl_s->info.row_stride, impl_s->n_rows);
      new_impl->CopyInfo(impl_s);
      bst_idx_t offset = 0;
      std::size_t k = 0;
      for (auto const& page_m : p_ext_fmat->GetBatches<EllpackPage>(&ctx, param)) {
        ASSERT_LT(k + 1, batch_ptr.size());
        ASSERT_EQ(page_m.BaseRowId(), batch_ptr[k]);
        ASSERT_EQ(page_m.Size(), batch_ptr[k + 1] - batch_ptr[k]);
        auto impl_m = page_m.Impl();
        offset += new_impl->Copy(&ctx, impl_m, offset);
        ++k;
      }
      ASSERT_EQ(k, static_cast<std::size_t>(p_ext_fmat->NumBatches()));
      AssertEllpackEq(&ctx, impl_s, new_impl.get());
    }
  }
};

TEST_P(EllpackHostCacheTest, Basic) {
  auto [sparsity, is_concat, cache_host_ratio, n_batches] = this->GetParam();
  this->Run(sparsity, is_concat, cache_host_ratio, n_batches);
}

INSTANTIATE_TEST_SUITE_P(
    ExtMemQuantileDMatrix, EllpackHostCacheTest,
    ::testing::Combine(::testing::Values(0.0f, 0.2f, 0.4f, 0.8f), ::testing::Bool(),
                       ::testing::Values(0.0f, 0.5f, 1.0f, ::xgboost::cuda_impl::AutoHostRatio()),
                       ::testing::Values(4ul, 7ul)));

TEST(EllpackHostCacheTest, Accessor) {
  auto ctx = MakeCUDACtx(0);
  auto param = BatchParam{32, tree::TrainParam::DftSparseThreshold()};
  param.prefetch_copy = false;
  std::size_t n_bytes = 0;
  {
    auto p_ext_fmat = RandomDataGenerator{128, 16, 0.0}
                          .Batches(4)
                          .Bins(param.max_bin)
                          .Device(ctx.Device())
                          .OnHost(true)
                          .MinPageCacheBytes(1024 * 1024 * 1024)
                          .CacheHostRatio(0.0)
                          .GenerateExtMemQuantileDMatrix("temp", true);
    ASSERT_EQ(p_ext_fmat->NumBatches(), 1);

    for (auto const& page : p_ext_fmat->GetBatches<EllpackPage>(&ctx, param)) {
      auto acc = page.Impl()->GetDeviceEllpack(&ctx, {});
      // Fully on device
      auto dacc = std::get_if<EllpackDeviceAccessor>(&acc);
      ASSERT_TRUE(dacc);
      n_bytes = page.Impl()->MemCostBytes();
    }
  }
  if (!curt::SupportsPageableMem()) {
    GTEST_SKIP_("Requires HMM or ATS.");
  }
  {
    std::size_t n_pages = 2;  // split for 2 pages
    auto p_ext_fmat = RandomDataGenerator{128, 16, 0.0}
                          .Batches(4)
                          .Bins(param.max_bin)
                          .Device(ctx.Device())
                          .OnHost(true)
                          .MinPageCacheBytes(n_bytes / n_pages)
                          .CacheHostRatio(0.5)
                          .GenerateExtMemQuantileDMatrix("temp", true);
    ASSERT_EQ(p_ext_fmat->NumBatches(), n_pages);
    for (auto const& page : p_ext_fmat->GetBatches<EllpackPage>(&ctx, param)) {
      auto acc = page.Impl()->GetDeviceEllpack(&ctx, {});
      // Host + device
      auto dacc = std::get_if<DoubleEllpackAccessor>(&acc);
      ASSERT_TRUE(dacc);
    }
  }
}
}  // namespace xgboost::data
