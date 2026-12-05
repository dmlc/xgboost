/**
 * Copyright 2019-2026, XGBoost contributors
 */
#include <thrust/binary_search.h>                       // for lower_bound,  upper_bound
#include <thrust/iterator/transform_output_iterator.h>  // for transform_output_iterator

#include <algorithm>          // for copy, stable_sort
#include <cuda/std/iterator>  // for distance
#include <cuda/std/tuple>     // for get, make_tuple, tuple
#include <limits>             // for numeric_limits
#include <numeric>            // for iota
#include <utility>            // for move
#include <vector>             // for vector

#include "../common/algorithm.cuh"          // for InclusiveScan
#include "../common/categorical.h"          // for IsCat
#include "../common/compressed_iterator.h"  // for CompressedIterator
#include "../common/cuda_compat.cuh"        // for CUDA compatibility
#include "../common/cuda_context.cuh"       // for CUDAContext
#include "../common/cuda_rt_utils.h"        // for SetDevice
#include "../common/cuda_stream.h"          // for StreamRef
#include "../common/hist_util.cuh"          // for HistogramCuts
#include "../common/ref_resource_view.cuh"  // for MakeFixedVecWithCudaMalloc
#include "../common/transform_iterator.h"   // for MakeIndexTransformIter
#include "device_adapter.cuh"               // for NoInfInData
#include "ellpack_page.cuh"                 // for EllpackPageImpl
#include "ellpack_page.h"                   // for EllpackPage
#include "gradient_index.h"                 // for GHistIndexMatrix
#include "xgboost/context.h"                // for Context
#include "xgboost/data.h"                   // for DMatrix

namespace xgboost {
EllpackPage::EllpackPage() : impl_{new EllpackPageImpl{}} {}

EllpackPageImpl::EllpackPageImpl() = default;

EllpackPage::EllpackPage(Context const* ctx, DMatrix* dmat, const BatchParam& param)
    : impl_{new EllpackPageImpl{ctx, dmat, param}} {}

EllpackPage::~EllpackPage() noexcept(false) = default;

EllpackPage::EllpackPage(EllpackPage&& that) { std::swap(impl_, that.impl_); }

[[nodiscard]] bst_idx_t EllpackPage::Size() const { return impl_->Size(); }

void EllpackPage::SetBaseRowId(std::size_t row_id) { impl_->SetBaseRowId(row_id); }

[[nodiscard]] common::HistogramCuts const& EllpackPage::Cuts() const {
  CHECK(impl_);
  return impl_->Cuts();
}

[[nodiscard]] bst_idx_t EllpackPage::BaseRowId() const { return this->Impl()->base_rowid; }

namespace {
// Writes the symbols of a page under construction. The buffer must be zero-initialised.
class EllpackWriter {
  common::CompressedBufferWriter sparse_;
  common::CompressedByteT* buffer_;
  // The dense layout, `fields_` is null for the sparse layout.
  EllpackField const* fields_;
  std::uint32_t row_words_;
  bst_idx_t row_stride_;
  std::uint32_t null_;

 public:
  EllpackWriter(Context const* ctx, EllpackPageImpl* page)
      : sparse_{page->NumSymbols()},
        buffer_{page->gidx_buffer.data()},
        fields_{page->Layout() ? page->Layout()->Fields(ctx) : nullptr},
        row_words_{page->Layout() ? page->Layout()->row_words : 0},
        row_stride_{page->info.row_stride},
        null_{static_cast<std::uint32_t>(page->NullValue())} {
    CHECK(ctx->IsCUDA());
  }

  /**
   * @brief Write the symbol of an entry given its position within a row.
   *
   * @param ridx   Row index local to the page.
   * @param idx    The feature for the dense layout, the index of the entry within the padded
   *               row for the sparse layout.
   * @param symbol The bin within the feature for the dense layout, the bin among the bins of
   *               all features for the sparse layout. The null value for a missing entry.
   */
  __device__ void operator()(bst_idx_t ridx, std::size_t idx, std::uint32_t symbol) {
    if (fields_ == nullptr) {
      sparse_.AtomicWriteSymbol(buffer_, symbol, ridx * row_stride_ + idx);
      return;
    }
    auto const field = fields_[idx];
    if (symbol == null_) {
      symbol = field.mask;
    }
    auto words = reinterpret_cast<unsigned int*>(buffer_) + ridx * row_words_ + field.word;
    auto shift = field.Shift();
    atomicOr(words, symbol << shift);
    if (field.Crosses()) {
      atomicOr(words + 1, symbol >> (32u - shift));
    }
  }
};
}  // anonymous namespace

// Bin each input data entry, store the bin indices in compressed form.
template <bool HasNoMissing, bool kDenseCompressed>
__global__ void CompressBinEllpackKernel(
    EllpackWriter wr,
    const size_t* __restrict__ row_ptrs,    // row offset of input data
    const Entry* __restrict__ entries,      // One batch of input data
    const float* __restrict__ cuts,         // HistogramCuts::cut_values_
    const uint32_t* __restrict__ cut_ptrs,  // HistogramCuts::cut_ptrs_
    common::Span<FeatureType const> feature_types,
    size_t base_row,  // batch_row_begin
    size_t n_rows, size_t row_stride, std::uint32_t null_gidx_value) {
  auto irow = threadIdx.x + blockIdx.x * blockDim.x;
  auto cpr_fidx = threadIdx.y + blockIdx.y * blockDim.y;  // compressed fidx
  if (irow >= n_rows || cpr_fidx >= row_stride) {
    return;
  }
  auto row_length = static_cast<decltype(cpr_fidx)>(row_ptrs[irow + 1] - row_ptrs[irow]);
  std::uint32_t bin = null_gidx_value;

  // When treating a sparse matrix as dense, we need to write null values in between valid
  // values. But we don't know where to write if the feature index is not recorded for a
  // missing value. Here we use binary search to ensure `cpr_fidx` is the same as `fidx`.
  if (kDenseCompressed && !HasNoMissing) {
    auto row_beg = entries + row_ptrs[irow] - row_ptrs[0];
    auto row_end = entries + row_ptrs[irow + 1] - row_ptrs[0];
    auto it = thrust::make_transform_iterator(dh::make_counting_iterator(0ul),
                                              [=](std::size_t i) { return row_beg[i].index; });
    auto it_end = it + cuda::std::distance(row_beg, row_end);
    auto res_it = thrust::lower_bound(thrust::seq, it, it_end, cpr_fidx);
    if (res_it == it_end || cpr_fidx != *res_it) {
      wr(irow + base_row, cpr_fidx, bin);
      return;
    }
    cpr_fidx = cuda::std::distance(it, res_it);
    SPAN_CHECK(cpr_fidx < row_length);
  }

  if (cpr_fidx < row_length) {
    // We are using sub-batch of a SparsePage, need to account for the first offset within
    // the sub-batch.
    //
    // The block.y idx is calculated using row_stride, which is the longest row. We can
    // use `compressed_fidx` to fully index the sparse page row.
    Entry entry = entries[row_ptrs[irow] - row_ptrs[0] + cpr_fidx];

    bst_feature_t fidx = entry.index;
    float fvalue = entry.fvalue;
    // {feature_cuts, n_cuts} forms the array of cuts of the current `feature'.
    float const* feature_cuts = &cuts[cut_ptrs[fidx]];
    auto n_cuts = cut_ptrs[fidx + 1] - cut_ptrs[fidx];

    bool is_cat = common::IsCat(feature_types, fidx);
    // Assigning the bin in current entry.
    // S.t.: fvalue < feature_cuts[bin]
    bin = std::numeric_limits<decltype(bin)>::max();
    if (is_cat) {
      auto it =
          dh::MakeTransformIterator<int>(feature_cuts, [](float v) { return common::AsCat(v); });
      bin = thrust::lower_bound(thrust::seq, it, it + n_cuts, common::AsCat(fvalue)) - it;
    } else {
      bin = thrust::upper_bound(thrust::seq, feature_cuts, feature_cuts + n_cuts, fvalue) -
            feature_cuts;
    }

    if (bin >= n_cuts) {
      bin = n_cuts - 1;
    }
    if (!kDenseCompressed) {
      // Sparse data, use the compressed fidx.  Add the number of bins in previous
      // features since we can't compress it based on feature-local index.
      bin += cut_ptrs[fidx];
    } else {
      // Write to the actual fidx for dense data.
      cpr_fidx = fidx;
    }
  }
  // Write to the gidx buffer for non-missing values.
  wr(irow + base_row, cpr_fidx, bin);
}

// Calculate the number of symbols for the compressed ellpack. Similar to what the CPU
// implementation does, we compress the dense data by subtracting the bin values with the
// starting bin of its feature if it's dense. In addition, we treat the data as dense if
// there's no compression to be made by using ellpack.
[[nodiscard]] EllpackPageImpl::Info CalcNumSymbols(
    Context const* ctx, bst_idx_t row_stride, bool is_dense,
    std::shared_ptr<common::HistogramCuts const> cuts) {
  // Return the total number of symbols (total number of bins plus 1 for missing)
  // The null value equals the total number of bins.
  bst_idx_t n_symbols = cuts->TotalBins() + 1;
  if (n_symbols == 1) {  // Empty DMatrix
    return {static_cast<bst_feature_t>(0), n_symbols};
  }

  bst_idx_t n_features = cuts->NumFeatures();
  cuts->cut_ptrs_.SetDevice(ctx->Device());
  common::Span<std::uint32_t const> dptrs = cuts->cut_ptrs_.ConstDeviceSpan();
  using PtrT = typename decltype(dptrs)::value_type;

  // Calculate the number of required symbols if we treat the data as dense.
  CUDAContext const* cuctx = ctx->CUDACtx();
  auto it = dh::MakeTransformIterator<PtrT>(
      dh::make_counting_iterator(1ul),
      [=] XGBOOST_DEVICE(std::size_t i) { return dptrs[i] - dptrs[i - 1]; });
  CHECK_GE(dptrs.size(), 2);
  auto n_symbols_dense =
      dh::Reduce(cuctx->CTP(), it, it + dptrs.size() - 1, PtrT{0}, dh::maximum<PtrT>{});
  // Decide the type of the data.
  CHECK_LE(row_stride, n_features);
  if (is_dense) {
    // No missing, hence no null value, hence no + 1 symbol.
    LOG(INFO) << "Ellpack is dense.";
    return {n_features, n_symbols_dense};
  } else if (n_features == row_stride) {
    // Treat the ellpack as dense if we can save memory.
    LOG(INFO) << "Ellpack is relatively dense.";
    return {n_features, n_symbols_dense + 1};  // +1 for missing value (null in ellpack)
  } else {
    LOG(INFO) << "Ellpack is sparse.";
    return {row_stride, n_symbols};
  }
}

[[nodiscard]] std::shared_ptr<EllpackLayout const> MakeEllpackLayout(
    Context const* ctx, common::HistogramCuts const& cuts, bst_idx_t row_stride, bool is_dense) {
  auto n_features = cuts.NumFeatures();
  if (row_stride != n_features) {
    return nullptr;
  }
  auto const& ptrs = cuts.cut_ptrs_.ConstHostVector();
  auto layout = std::make_shared<EllpackLayout>();
  auto& fields = layout->fields;
  fields.resize(n_features);

  constexpr std::uint32_t kWordBits = 32;
  std::vector<std::uint32_t> bits(n_features, 0);
  for (bst_feature_t fidx = 0; fidx < n_features; ++fidx) {
    // One more symbol for the missing value.
    std::uint64_t n_symbols = ptrs[fidx + 1] - ptrs[fidx] + (is_dense ? 0 : 1);
    while ((std::uint64_t{1} << bits[fidx]) < n_symbols) {
      ++bits[fidx];
    }
    CHECK_LE(bits[fidx], kWordBits);
  }
  // The symbols follow each other, the widest first: a symbol whose width is a power of two
  // then begins at a multiple of its width and does not continue into the next word, unless
  // a symbol of another width comes before it.
  std::vector<bst_feature_t> order(n_features);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(),
                   [&](bst_feature_t l, bst_feature_t r) { return bits[l] > bits[r]; });
  std::uint64_t n_bits = 0;
  for (auto fidx : order) {
    auto mask = static_cast<std::uint32_t>((std::uint64_t{1} << bits[fidx]) - 1);
    auto word = static_cast<std::uint32_t>(n_bits / kWordBits);
    auto shift = static_cast<std::uint32_t>(n_bits % kWordBits);
    if (bits[fidx] == 0) {
      // A feature with a single symbol takes no bits, the first word of the row is always
      // valid to read.
      word = 0;
      shift = 0;
    } else if (shift + bits[fidx] > kWordBits) {
      shift |= EllpackField::kCrossBit;
    }
    fields[fidx] = EllpackField{ptrs[fidx], mask, word, shift};
    n_bits += bits[fidx];
  }
  // The row is rounded up to whole words.
  CHECK_LE(common::DivRoundUp(n_bits, kWordBits), std::numeric_limits<std::uint32_t>::max());
  layout->row_words = static_cast<std::uint32_t>(common::DivRoundUp(n_bits, kWordBits));
  if (n_features != 0) {
    // Features with a single symbol take no bits.
    layout->row_words = std::max(layout->row_words, std::uint32_t{1});
  }
  if (ctx->IsCUDA()) {
    curt::SetDevice(ctx->Ordinal());
    dh::CopyTo(fields, &layout->d_fields, ctx->CUDACtx()->Stream());
  }
  return layout;
}

[[nodiscard]] std::size_t EllpackBufferBytes(EllpackLayout const* layout,
                                             EllpackPageImpl::Info const& info, bst_idx_t n_rows) {
  if (layout == nullptr) {
    return common::CompressedBufferWriter::CalculateBufferSize(info.row_stride * n_rows,
                                                               info.n_symbols);
  }
  // The accessor requires a non-empty buffer.
  return std::max(static_cast<std::size_t>(n_rows) * layout->row_words * sizeof(std::uint32_t),
                  2 * sizeof(std::uint32_t));
}

void EllpackPageImpl::InitLayout(Context const* ctx) {
  CHECK(this->cuts_);
  this->layout_ = MakeEllpackLayout(ctx, *this->cuts_, this->info.row_stride, this->is_dense);
}

// Construct an ELLPACK matrix with the given number of empty rows.
EllpackPageImpl::EllpackPageImpl(Context const* ctx,
                                 std::shared_ptr<common::HistogramCuts const> cuts, bool is_dense,
                                 bst_idx_t row_stride, bst_idx_t n_rows)
    : cuts_{std::move(cuts)},
      is_dense{is_dense},
      n_rows{n_rows},
      info{CalcNumSymbols(ctx, row_stride, is_dense, this->cuts_)} {
  monitor_.Init("ellpack_page");
  curt::SetDevice(ctx->Ordinal());
  this->cuts_->SetDevice(ctx->Device());

  this->InitCompressedData(ctx);
}

EllpackPageImpl::EllpackPageImpl(Context const* ctx,
                                 std::shared_ptr<common::HistogramCuts const> cuts,
                                 const SparsePage& page, bool is_dense, size_t row_stride,
                                 common::Span<FeatureType const> feature_types)
    : cuts_{std::move(cuts)},
      is_dense{is_dense},
      n_rows{page.Size()},
      info{CalcNumSymbols(ctx, row_stride, is_dense, this->cuts_)} {
  monitor_.Init("ellpack_page");
  curt::SetDevice(ctx->Ordinal());
  this->cuts_->SetDevice(ctx->Device());

  this->InitCompressedData(ctx);
  this->CreateHistIndices(ctx, page, feature_types);
}

// Construct an ELLPACK matrix in memory.
EllpackPageImpl::EllpackPageImpl(Context const* ctx, DMatrix* p_fmat, const BatchParam& param)
    // Create the quantile sketches for the dmatrix and initialize HistogramCuts.
    : cuts_{param.hess.empty()
                ? std::make_shared<common::HistogramCuts>(
                      common::DeviceSketch(ctx, p_fmat, param.max_bin))
                : std::make_shared<common::HistogramCuts>(
                      common::DeviceSketchWithHessian(ctx, p_fmat, param.max_bin, param.hess))},
      is_dense{p_fmat->IsDense()},
      n_rows{p_fmat->Info().num_row_},
      info{CalcNumSymbols(ctx, GetRowStride(p_fmat), p_fmat->IsDense(), this->cuts_)} {
  monitor_.Init("ellpack_page");
  curt::SetDevice(ctx->Ordinal());

  this->InitCompressedData(ctx);

  p_fmat->Info().feature_types.SetDevice(ctx->Device());
  auto ft = p_fmat->Info().feature_types.ConstDeviceSpan();
  CHECK(p_fmat->SingleColBlock());
  for (auto const& page : p_fmat->GetBatches<SparsePage>()) {
    this->CreateHistIndices(ctx, page, ft);
  }
}

template <typename AdapterBatchT, typename IterT>
struct WriteCompressedEllpackFunctor {
  WriteCompressedEllpackFunctor(const EllpackWriter& writer, AdapterBatchT batch,
                                EllpackAccessorImpl<IterT> accessor,
                                common::Span<FeatureType const> feature_types,
                                const data::IsValidFunctor& is_valid)
      : writer(writer),
        batch(std::move(batch)),
        accessor(std::move(accessor)),
        feature_types(std::move(feature_types)),
        is_valid(is_valid) {}

  EllpackWriter writer;
  AdapterBatchT batch;
  EllpackAccessorImpl<IterT> accessor;
  common::Span<FeatureType const> feature_types;
  data::IsValidFunctor is_valid;

  // Tuple[0] = The row index of the input, used as a key to define segments
  // Tuple[1] = Scanned flags of valid elements for each row
  // Tuple[2] = The index in the input data
  using Tuple = cuda::std::tuple<bst_idx_t, bst_idx_t, bst_idx_t>;

  // Write an entry at the given position within its row.
  template <bool kIsDenseCompressed>
  __device__ void Write(data::COOTuple const& e, std::size_t idx) {
    bst_bin_t bin_idx = 0;
    if (common::IsCat(feature_types, e.column_idx)) {
      bin_idx = accessor.template SearchBin<true>(e.value, e.column_idx);
    } else {
      bin_idx = accessor.template SearchBin<false>(e.value, e.column_idx);
    }
    if constexpr (kIsDenseCompressed) {
      bin_idx -= accessor.feature_segments[e.column_idx];
    }
    writer(e.row_idx, idx, bin_idx);
  }
  // Used for dense or as dense data.
  __device__ void operator()(bst_idx_t i) {
    auto e = batch.GetElement(i);
    if (is_valid(e)) {
      this->Write<true>(e, e.column_idx);
    } else {
      writer(e.row_idx, e.column_idx, accessor.NullValue());
    }
  }
  // Used for sparse data.
  __device__ size_t operator()(Tuple const& out) {
    auto e = batch.GetElement(cuda::std::get<2>(out));
    if (is_valid(e)) {
      // -1 because the scan is inclusive
      this->Write<false>(e, cuda::std::get<1>(out) - 1);
    }
    return 0;
  }
};

template <typename Tuple>
struct TupleScanOp {
  __device__ Tuple operator()(Tuple a, Tuple b) {
    // Key equal
    if (cuda::std::get<0>(a) == cuda::std::get<0>(b)) {
      cuda::std::get<1>(b) += cuda::std::get<1>(a);
      return b;
    }
    // Not equal
    return b;
  }
};

// Here the data is already correctly ordered and simply needs to be compacted
// to remove missing data
template <bool kIsDenseCompressed, typename AdapterBatchT>
void CopyDataToEllpack(Context const* ctx, const AdapterBatchT& batch,
                       common::Span<FeatureType const> feature_types, EllpackPageImpl* dst,
                       float missing) {
  data::IsValidFunctor is_valid(missing);
  bool valid = data::NoInfInData(ctx, batch, is_valid);
  CHECK(valid) << error::InfInData();

  auto cnt = dh::make_counting_iterator(0llu);
  EllpackWriter writer{ctx, dst};

  auto get_ridx = [=] __device__(std::size_t idx) {
    return batch.GetElement(idx).row_idx;
  };  // NOLINT
  auto get_is_valid = [=] __device__(std::size_t idx) -> std::size_t {
    return is_valid(batch.GetElement(idx));
  };
  dst->Visit(ctx, {}, [&](auto&& device_accessor) {
    using IterT = typename std::remove_reference_t<decltype(device_accessor)>::IterType;
    // We redirect the scan output into this functor to do the actual writing
    using Tuple = typename WriteCompressedEllpackFunctor<AdapterBatchT, IterT>::Tuple;
    dh::TypedDiscard<Tuple> discard;
    WriteCompressedEllpackFunctor<AdapterBatchT, IterT> functor{writer, batch, device_accessor,
                                                                feature_types, is_valid};
    // For dense compressed data, we can simply copy the data with the input position.
    if (kIsDenseCompressed) {
      CHECK(batch.NumRows() == 0 || batch.NumCols() == dst->info.row_stride);
      thrust::for_each_n(ctx->CUDACtx()->CTP(), cnt, dst->Size() * dst->info.row_stride, functor);
      return;
    }

    // Some witchcraft happens here.
    //
    // The goal is to copy valid elements out of the input to an ELLPACK matrix with a given
    // row stride, using no extra working memory Standard stream compaction needs to be
    // modified to do this, so we manually define a segmented stream compaction via
    // operators on an inclusive scan. The output of this inclusive scan is fed to a custom
    // function which works out the correct output position
    auto key_iter = dh::MakeTransformIterator<size_t>(cnt, get_ridx);
    auto value_iter = dh::MakeTransformIterator<size_t>(cnt, get_is_valid);

    auto key_value_index_iter =
        thrust::make_zip_iterator(cuda::std::make_tuple(key_iter, value_iter, cnt));
    thrust::transform_output_iterator<decltype(functor), decltype(discard)> out(discard, functor);
    common::InclusiveScan(ctx, key_value_index_iter, out, TupleScanOp<Tuple>{}, batch.Size());
  });
}

void WriteNullValues(Context const* ctx, EllpackPageImpl* dst,
                     common::Span<size_t const> row_counts) {
  // Write the null values
  auto null = dst->NullValue();
  EllpackWriter writer{ctx, dst};
  auto row_stride = dst->info.row_stride;
  auto n = row_stride * dst->n_rows;
  dh::LaunchN(n, ctx->CUDACtx()->Stream(), [=] __device__(bst_idx_t idx) mutable {
    size_t row_idx = idx / row_stride;
    size_t row_offset = idx % row_stride;
    if (row_offset >= row_counts[row_idx]) {
      writer(row_idx, row_offset, null);
    }
  });
}

template <typename AdapterBatch>
EllpackPageImpl::EllpackPageImpl(Context const* ctx, AdapterBatch batch, float missing,
                                 bool is_dense, common::Span<bst_idx_t const> row_counts,
                                 common::Span<FeatureType const> feature_types,
                                 bst_idx_t row_stride, bst_idx_t n_rows,
                                 std::shared_ptr<common::HistogramCuts const> cuts)
    : EllpackPageImpl{ctx, cuts, is_dense, row_stride, n_rows} {
  curt::SetDevice(ctx->Ordinal());

  if (this->IsDenseCompressed()) {
    CopyDataToEllpack<true>(ctx, batch, feature_types, this, missing);
  } else {
    CopyDataToEllpack<false>(ctx, batch, feature_types, this, missing);
    WriteNullValues(ctx, this, row_counts);
  }
}

#define ELLPACK_BATCH_SPECIALIZE(__BATCH_T)                                                  \
  template EllpackPageImpl::EllpackPageImpl(                                                 \
      Context const* ctx, __BATCH_T batch, float missing, bool is_dense,                     \
      common::Span<bst_idx_t const> row_counts_span,                                         \
      common::Span<FeatureType const> feature_types, bst_idx_t row_stride, bst_idx_t n_rows, \
      std::shared_ptr<common::HistogramCuts const> cuts);

ELLPACK_BATCH_SPECIALIZE(data::CudfAdapterBatch)
ELLPACK_BATCH_SPECIALIZE(data::EncCudfAdapterBatch)
ELLPACK_BATCH_SPECIALIZE(data::CupyAdapterBatch)

#undef ELLPACK_BATCH_SPECIALIZE

namespace {
template <typename T>
void CopyGHistToEllpack(Context const* ctx, GHistIndexMatrix const& page,
                        common::Span<bst_idx_t const> d_row_ptr, bst_idx_t row_stride,
                        bst_bin_t null, common::Span<bst_feature_t const> d_cut_ptrs,
                        EllpackWriter writer) {
  dh::device_vector<uint8_t> data(page.index.begin(), page.index.end());
  auto d_data = dh::ToSpan(data);

  // GPU employs the same dense compression as CPU, no need to handle page.index.Offset()
  auto cuctx = ctx->CUDACtx();

  bool dense_compress = row_stride == page.Features() && !page.IsDense();
  auto n_samples = page.Size();
  auto cnt = dh::make_counting_iterator(0ul);
  auto ptr = reinterpret_cast<T const*>(d_data.data());
  auto fn = [=] __device__(std::size_t i) mutable {
    auto [ridx, fidx] = linalg::UnravelIndex(i, n_samples, row_stride);
    auto r_begin = d_row_ptr[ridx];
    auto r_end = d_row_ptr[ridx + 1];
    auto r_size = r_end - r_begin;

    bst_bin_t bin_idx;
    if (dense_compress) {
      auto f_begin = d_cut_ptrs[fidx];
      auto f_end = d_cut_ptrs[fidx + 1];
      // CPU gidx is not compressed, can be used for binary search.
      bin_idx = common::BinarySearchBin(r_begin, r_end, ptr, f_begin, f_end);
      if (bin_idx == -1) {
        bin_idx = null;
      } else {
        bin_idx -= d_cut_ptrs[fidx];
      }
    } else if (fidx >= r_size) {
      bin_idx = null;
    } else {
      bin_idx = ptr[r_begin + fidx];
    }

    writer(ridx, fidx, bin_idx);
  };
  thrust::for_each_n(cuctx->CTP(), cnt, row_stride * page.Size(), fn);
}
}  // anonymous namespace

EllpackPageImpl::EllpackPageImpl(Context const* ctx, GHistIndexMatrix const& page,
                                 common::Span<FeatureType const> ft)
    : cuts_{[&] {
        auto cuts = std::make_shared<common::HistogramCuts>(page.cut);
        cuts->SetDevice(ctx->Device());
        return cuts;
      }()},
      is_dense{page.IsDense()},
      base_rowid{page.base_rowid},
      n_rows{page.Size()},
      info{CalcNumSymbols(
          ctx,
          [&] {
            if (page.Size() == 0) {
              return static_cast<typename decltype(page.row_ptr)::value_type>(0);
            }
            CHECK_GE(page.row_ptr.size(), 2);
            auto it = common::MakeIndexTransformIter(
                [&](bst_idx_t i) { return page.row_ptr[i + 1] - page.row_ptr[i]; });
            return *std::max_element(it, it + page.Size());
          }(),
          page.IsDense(), cuts_)} {
  this->monitor_.Init("ellpack_page");
  CHECK(ctx->IsCUDA());
  this->InitCompressedData(ctx);

  // copy gidx
  dh::device_vector<size_t> row_ptr(page.row_ptr.size());
  auto d_row_ptr = dh::ToSpan(row_ptr);
  dh::safe_cuda(cudaMemcpyAsync(d_row_ptr.data(), page.row_ptr.data(), d_row_ptr.size_bytes(),
                                cudaMemcpyHostToDevice, ctx->CUDACtx()->Stream()));

  this->monitor_.Start("CopyGHistToEllpack");
  this->Visit(ctx, ft, [&](auto&& accessor) {
    common::DispatchBinType(page.index.GetBinTypeSize(), [&](auto t) {
      using T = decltype(t);
      CopyGHistToEllpack<T>(ctx, page, d_row_ptr, this->info.row_stride, accessor.NullValue(),
                            this->cuts_->cut_ptrs_.ConstDeviceSpan(), EllpackWriter{ctx, this});
    });
  });
  this->monitor_.Stop("CopyGHistToEllpack");
}

EllpackPageImpl::~EllpackPageImpl() noexcept(false) = default;

// A functor that copies the data from one EllpackPage to another.
template <typename IterT>
struct CopyPage {
  common::CompressedBufferWriter cbw;
  common::CompressedByteT* dst_data_d;
  IterT src_iterator_d;
  // The number of elements to skip.
  size_t offset;

  CopyPage(EllpackPageImpl* dst, EllpackAccessorImpl<IterT> src, size_t offset)
      : cbw{dst->NumSymbols()},
        dst_data_d{dst->gidx_buffer.data()},
        src_iterator_d{src.gidx_iter},
        offset{offset} {}

  __device__ void operator()(std::size_t element_id) {
    cbw.AtomicWriteSymbol(dst_data_d, src_iterator_d[element_id], element_id + offset);
  }
};

// A functor that copies the rows of a page in the dense layout to another, word by word.
template <typename IterT>
struct CopyDensePage {
  std::uint32_t* dst_words;
  IterT src_iter;

  __device__ void operator()(std::size_t word_idx) {
    dst_words[word_idx] = src_iter.Word(word_idx);
  }
};

// Copy the data from the given EllpackPage to the current page.
bst_idx_t EllpackPageImpl::Copy(Context const* ctx, EllpackPageImpl const* page, bst_idx_t offset) {
  monitor_.Start(__func__);
  bst_idx_t n_elements = page->n_rows * page->info.row_stride;
  CHECK_NE(this, page);
  CHECK_EQ(this->info.row_stride, page->info.row_stride);
  CHECK_EQ(this->NumSymbols(), page->NumSymbols());
  CHECK_GE(this->n_rows * this->info.row_stride, offset + n_elements);
  CHECK_EQ(this->IsDense(), page->IsDense());
  if (n_elements == 0) {
    monitor_.Stop(__func__);
    return n_elements;
  }
  page->Visit(ctx, {}, [&](auto&& src) {
    using IterT = typename std::remove_reference_t<decltype(src)>::IterType;
    if (this->layout_) {
      // Whole rows are skipped.
      CHECK_EQ(offset % this->info.row_stride, 0);
      auto row_words = this->layout_->row_words;
      CHECK_EQ(row_words, src.row_words);
      auto dst_words = reinterpret_cast<std::uint32_t*>(this->gidx_buffer.data()) +
                       offset / this->info.row_stride * row_words;
      thrust::for_each_n(ctx->CUDACtx()->CTP(), dh::make_counting_iterator(0ul),
                         page->n_rows * row_words, CopyDensePage<IterT>{dst_words, src.gidx_iter});
    } else {
      thrust::for_each_n(ctx->CUDACtx()->CTP(), dh::make_counting_iterator(0ul), n_elements,
                         CopyPage{this, src, offset});
    }
  });
  monitor_.Stop(__func__);
  return n_elements;
}

void EllpackPageImpl::SetCuts(std::shared_ptr<common::HistogramCuts const> cuts) {
  cuts_ = std::move(cuts);
}

// Initialize the buffer to stored compressed features.
void EllpackPageImpl::InitCompressedData(Context const* ctx) {
  monitor_.Start(__func__);
  this->InitLayout(ctx);
  // Required buffer size for storing data matrix in ELLPack format.
  std::size_t compressed_size_bytes =
      EllpackBufferBytes(this->layout_.get(), this->info, this->n_rows);
  auto init = static_cast<common::CompressedByteT>(0);
  gidx_buffer = common::MakeFixedVecWithCudaMalloc(ctx, compressed_size_bytes, init);
  monitor_.Stop(__func__);
}

// Compress a CSR page into ELLPACK.
void EllpackPageImpl::CreateHistIndices(Context const* ctx, const SparsePage& row_batch,
                                        common::Span<FeatureType const> feature_types) {
  if (row_batch.Size() == 0) {
    return;
  }

  this->monitor_.Start(__func__);
  auto null_gidx_value = this->NullValue();

  auto const& offset_vec = row_batch.offset.ConstHostVector();

  // bin and compress entries in batches of rows
  size_t gpu_batch_nrows =
      std::min(curt::TotalMemory() / (16 * this->info.row_stride * sizeof(Entry)),
               static_cast<size_t>(row_batch.Size()));

  size_t gpu_nbatches = common::DivRoundUp(row_batch.Size(), gpu_batch_nrows);
  EllpackWriter writer{ctx, this};

  for (size_t gpu_batch = 0; gpu_batch < gpu_nbatches; ++gpu_batch) {
    size_t batch_row_begin = gpu_batch * gpu_batch_nrows;
    size_t batch_row_end = std::min((gpu_batch + 1) * gpu_batch_nrows, row_batch.Size());
    size_t batch_nrows = batch_row_end - batch_row_begin;

    const auto ent_cnt_begin = offset_vec[batch_row_begin];
    const auto ent_cnt_end = offset_vec[batch_row_end];

    /*! \brief row offset in SparsePage (the input data). */
    using OffT = typename std::remove_reference_t<decltype(offset_vec)>::value_type;
    dh::DeviceUVector<OffT> row_ptrs(batch_nrows + 1);
    auto size =
        std::distance(offset_vec.data() + batch_row_begin, offset_vec.data() + batch_row_end + 1);
    dh::safe_cuda(cudaMemcpyAsync(row_ptrs.data(), offset_vec.data() + batch_row_begin,
                                  size * sizeof(OffT), cudaMemcpyDefault,
                                  ctx->CUDACtx()->Stream()));

    // number of entries in this batch.
    size_t n_entries = ent_cnt_end - ent_cnt_begin;
    dh::DeviceUVector<Entry> entries_d(n_entries);
    // copy data entries to device.
    if (row_batch.data.DeviceCanRead()) {
      auto const& d_data = row_batch.data.ConstDeviceSpan();
      dh::safe_cuda(cudaMemcpyAsync(entries_d.data(), d_data.data() + ent_cnt_begin,
                                    n_entries * sizeof(Entry), cudaMemcpyDefault,
                                    ctx->CUDACtx()->Stream()));
    } else {
      const std::vector<Entry>& data_vec = row_batch.data.ConstHostVector();
      dh::safe_cuda(cudaMemcpyAsync(entries_d.data(), data_vec.data() + ent_cnt_begin,
                                    n_entries * sizeof(Entry), cudaMemcpyDefault,
                                    ctx->CUDACtx()->Stream()));
    }

    const dim3 block3(32, 8, 1);  // 256 threads
    const dim3 grid3(common::DivRoundUp(batch_nrows, block3.x),
                     common::DivRoundUp(this->info.row_stride, block3.y), 1);
    auto launcher = [&](auto kernel) {
      this->Visit(ctx, {}, [&](auto&& device_accessor) {
        dh::LaunchKernel{grid3, block3, 0, ctx->CUDACtx()->Stream()}(  // NOLINT
            kernel, writer, row_ptrs.data(), entries_d.data(),
            device_accessor.gidx_fvalue_map.data(), device_accessor.feature_segments, feature_types,
            batch_row_begin, batch_nrows, this->info.row_stride, null_gidx_value);
      });
    };
    if (this->IsDense()) {
      launcher(CompressBinEllpackKernel<true, true>);
    } else {
      if (this->IsDenseCompressed()) {
        launcher(CompressBinEllpackKernel<false, true>);
      } else {
        launcher(CompressBinEllpackKernel<false, false>);
      }
    }
  }
  this->monitor_.Stop(__func__);
}

// Return the number of rows contained in this page.
[[nodiscard]] bst_idx_t EllpackPageImpl::Size() const { return n_rows; }

[[nodiscard]] std::size_t EllpackPageImpl::MemCostBytes() const {
  return this->gidx_buffer.size_bytes() + sizeof(this->is_dense) + sizeof(this->n_rows) +
         sizeof(this->base_rowid) + sizeof(this->info) + this->d_gidx_buffer.size_bytes();
}

[[nodiscard]] EllpackAccessor EllpackPageImpl::GetDeviceEllpack(
    Context const* ctx, common::Span<FeatureType const> feature_types) const {
  // The compress iterator reads at least 5 bytes. The `CalculateBufferSize` method should
  // guarantee that.
  CHECK_GE(this->gidx_buffer.size_bytes() + this->d_gidx_buffer.size_bytes(), 5);
  auto null = this->NullValue();
  if (d_gidx_buffer.empty()) {
    auto iter = common::CompressedIterator<std::uint32_t>{gidx_buffer.data(), this->NumSymbols()};
    return EllpackDeviceAccessor{
        ctx,  this->cuts_, this->info.row_stride, this->base_rowid, this->n_rows,
        iter, null,        this->IsDense(),       feature_types,    this->layout_.get()};
  } else {
    // The dense layout is read in whole words.
    CHECK(!this->layout_ || gidx_buffer.size_bytes() % sizeof(std::uint32_t) == 0);
    auto iter = common::DoubleCompressedIter<std::uint32_t>{
        gidx_buffer.data(), gidx_buffer.size_bytes(), d_gidx_buffer.data(), this->NumSymbols()};
    return DoubleEllpackAccessor{
        ctx,  this->cuts_, this->info.row_stride, this->base_rowid, this->n_rows,
        iter, null,        this->IsDense(),       feature_types,    this->layout_.get()};
  }
}

[[nodiscard]] EllpackAccessor EllpackPageImpl::GetHostEllpack(
    Context const* ctx, std::vector<common::CompressedByteT>* h_gidx_buffer,
    common::Span<FeatureType const> feature_types) const {
  CHECK_GE(this->gidx_buffer.size_bytes() + this->d_gidx_buffer.size_bytes(), 5);
  auto null = this->NullValue();

  // The accessor reads on the host.
  Context cpu_ctx;
  auto sctx = ctx->IsCPU() ? ctx : &cpu_ctx;

  h_gidx_buffer->resize(this->gidx_buffer.size() + this->d_gidx_buffer.size());
  if (!this->gidx_buffer.empty()) {
    dh::safe_cuda(cudaMemcpyAsync(h_gidx_buffer->data(), this->gidx_buffer.data(),
                                  this->gidx_buffer.size_bytes(), cudaMemcpyDefault,
                                  ctx->CUDACtx()->Stream()));
  }

  if (!d_gidx_buffer.empty()) {
    auto dst = h_gidx_buffer->data() + this->gidx_buffer.size_bytes();
    auto src = d_gidx_buffer.data();
    dh::safe_cuda(cudaMemcpyAsync(dst, src, this->d_gidx_buffer.size_bytes(), cudaMemcpyDefault,
                                  ctx->CUDACtx()->Stream()));

    CHECK(!this->layout_ || gidx_buffer.size_bytes() % sizeof(std::uint32_t) == 0);
    auto iter = common::DoubleCompressedIter<std::uint32_t>{
        h_gidx_buffer->data(), gidx_buffer.size_bytes(), dst, this->NumSymbols()};
    return DoubleEllpackAccessor{
        sctx, this->cuts_, this->info.row_stride, this->base_rowid, this->n_rows,
        iter, null,        this->IsDense(),       feature_types,    this->layout_.get()};
  }

  auto iter = common::CompressedIterator<std::uint32_t>{h_gidx_buffer->data(), this->NumSymbols()};
  return EllpackDeviceAccessor{
      sctx, this->cuts_, this->info.row_stride, this->base_rowid, this->n_rows,
      iter, null,        this->IsDense(),       feature_types,    this->layout_.get()};
}

namespace {
template <typename Accessor>
struct CntOp {
  Accessor d_acc;
  explicit CntOp(Accessor d_acc) : d_acc{std::move(d_acc)} {}
  XGBOOST_DEVICE auto operator()(std::size_t i) {
    return d_acc.GetSymbol(i / d_acc.row_stride, i % d_acc.row_stride);
  }
};
template <typename Accessor>
struct NotNullOp {
  Accessor d_acc;
  explicit NotNullOp(Accessor d_acc) : d_acc{std::move(d_acc)} {}

  template <typename T>
  XGBOOST_DEVICE auto operator()(T gidx) -> bool {
    return gidx != d_acc.NullValue();
  }
};
}  // namespace

[[nodiscard]] bst_idx_t EllpackPageImpl::NumNonMissing(
    Context const* ctx, common::Span<FeatureType const> feature_types) const {
  if (this->IsDense()) {
    return this->n_rows * this->info.row_stride;
  }
  return this->Visit(ctx, feature_types, [&](auto&& d_acc) -> bst_idx_t {
    auto it = thrust::make_transform_iterator(dh::make_counting_iterator(0ull), CntOp{d_acc});
    return thrust::count_if(ctx->CUDACtx()->CTP(), it, it + d_acc.row_stride * d_acc.n_rows,
                            NotNullOp{d_acc});
  });
}
}  // namespace xgboost
