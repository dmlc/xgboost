/**
 * Copyright 2019-2026, XGBoost contributors
 */
#include <dmlc/registry.h>

#include <cstddef>  // for size_t
#include <vector>   // for vector

#include "../common/cuda_context.cuh"     // for CUDAContext
#include "../common/cuda_stream.h"        // for Event
#include "../common/io.h"                 // for AlignedResourceReadStream, AlignedFileWriteStream
#include "../common/ref_resource_view.h"  // for ReadVec, WriteVec
#include "ellpack_page.cuh"               // for EllpackPage
#include "ellpack_page_raw_format.h"
#include "ellpack_page_source.h"

namespace xgboost::data {
DMLC_REGISTRY_FILE_TAG(ellpack_page_raw_format);

namespace {
// Function to support system without HMM or ATS
[[nodiscard]] bool ReadDeviceVec(Context const* ctx, common::AlignedResourceReadStream* fi,
                                 EllpackPagePool* pool,
                                 common::RefResourceView<common::CompressedByteT>* vec) {
  xgboost_NVTX_FN_RANGE();

  std::uint64_t n{0};
  if (!fi->Read(&n)) {
    return false;
  }
  if (n == 0) {
    return true;
  }

  auto expected_bytes = sizeof(common::CompressedByteT) * n;

  auto [ptr, n_bytes] = fi->Consume(expected_bytes);
  if (n_bytes != expected_bytes) {
    return false;
  }

  *vec = pool->Allocate(expected_bytes);
  dh::safe_cuda(
      cudaMemcpyAsync(vec->data(), ptr, n_bytes, cudaMemcpyDefault, ctx->CUDACtx()->Stream()));
  return true;
}
}  // namespace

#define RET_IF_NOT(expr) \
  if (!(expr)) {         \
    return false;        \
  }

[[nodiscard]] bool EllpackPageRawFormat::Read(EllpackPage* page,
                                              common::AlignedResourceReadStream* fi) {
  xgboost_NVTX_FN_RANGE();
  bst_idx_t n_rows{0}, row_stride{0}, base_rowid{0}, n_symbols{0};
  bool is_dense{false};
  common::RefResourceView<common::CompressedByteT> gidx_buffer;

  RET_IF_NOT(fi->Read(&n_rows));
  RET_IF_NOT(fi->Read(&is_dense));
  RET_IF_NOT(fi->Read(&row_stride));

  if (this->param_.prefetch_copy || !has_hmm_ats_) {
    RET_IF_NOT(ReadDeviceVec(ctx_, fi, pool_, &gidx_buffer));
  } else {
    RET_IF_NOT(common::ReadVec(fi, &gidx_buffer));
  }
  RET_IF_NOT(fi->Read(&base_rowid));
  RET_IF_NOT(fi->Read(&n_symbols));

  *page->Impl() = EllpackPageImpl{ctx_,      this->cuts_, is_dense,   row_stride,
                                  n_symbols, n_rows,      base_rowid, std::move(gidx_buffer)};

  ctx_->CUDACtx()->Stream().Sync();
  return true;
}

[[nodiscard]] std::size_t EllpackPageRawFormat::Write(EllpackPage const& page,
                                                      common::AlignedFileWriteStream* fo) {
  xgboost_NVTX_FN_RANGE();

  std::size_t bytes{0};
  auto* impl = page.Impl();
  bytes += fo->Write(impl->n_rows);
  bytes += fo->Write(impl->is_dense);
  bytes += fo->Write(impl->info.row_stride);
  std::vector<common::CompressedByteT> h_gidx_buffer;
  // write data into the h_gidx_buffer
  [[maybe_unused]] auto h_accessor = impl->GetHostEllpack(ctx_, &h_gidx_buffer);
  bytes += common::WriteVec(fo, h_gidx_buffer);
  bytes += fo->Write(impl->base_rowid);
  bytes += fo->Write(impl->NumSymbols());

  ctx_->CUDACtx()->Stream().Sync();
  return bytes;
}

[[nodiscard]] bool EllpackPageRawFormat::Read(EllpackPage* page, EllpackHostCacheStream* fi) const {
  xgboost_NVTX_FN_RANGE_C(252, 198, 3);

  auto* impl = page->Impl();
  CHECK(this->cuts_->cut_values_.DeviceCanRead());

  auto stream = ctx_->CUDACtx()->Stream();

  auto dispatch = [&] {
    fi->Read(ctx_, page, this->param_.prefetch_copy || !this->has_hmm_ats_, pool_);
    impl->SetCuts(this->cuts_);
  };

  if (ConsoleLogger::GlobalVerbosity() == ConsoleLogger::LogVerbosity::kDebug) {
    curt::Event start{false}, stop{false};
    float milliseconds = 0;
    start.Record(stream);

    dispatch();

    stop.Record(stream);
    stop.Sync();
    dh::safe_cuda(cudaEventElapsedTime(&milliseconds, start, stop));
    double n_bytes = page->Impl()->MemCostBytes();
    double tp = (n_bytes / static_cast<double>((1ul << 30))) * 1000.0 / milliseconds;
    LOG(DEBUG) << "Ellpack " << __func__ << " throughput:" << tp << "GB/s";
  } else {
    dispatch();
  }

  stream.Sync();

  return true;
}

[[nodiscard]] std::size_t EllpackPageRawFormat::Write(EllpackPage const& page,
                                                      EllpackHostCacheStream* fo) const {
  xgboost_NVTX_FN_RANGE_C(3, 252, 198);

  bool new_page = fo->Write(ctx_, page);
  ctx_->CUDACtx()->Stream().Sync();

  if (new_page) {
    auto cache = fo->Share();
    return cache->SizeBytes(cache->Size() - 1);  // last page
  } else {
    return InvalidPageSize();
  }
}

#undef RET_IF_NOT
}  // namespace xgboost::data
