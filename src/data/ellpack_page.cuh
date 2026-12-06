/**
 * Copyright 2019-2026, XGBoost Contributors
 */
#ifndef XGBOOST_DATA_ELLPACK_PAGE_CUH_
#define XGBOOST_DATA_ELLPACK_PAGE_CUH_

#include <thrust/binary_search.h>

#include <cstdint>  // for uint32_t
#include <limits>   // for numeric_limits
#include <memory>   // for shared_ptr
#include <vector>   // for vector

#include "../common/categorical.h"
#include "../common/compressed_iterator.h"
#include "../common/device_helpers.cuh"
#include "../common/hist_util.h"
#include "../common/ref_resource_view.h"  // for RefResourceView
#include "ellpack_page.h"
#include "xgboost/data.h"

namespace xgboost {
/**
 * @brief The position of a feature's symbol within a row of the dense ELLPACK.
 *
 * Each feature has its own symbol width, given by its number of bins. The symbols of a row
 * follow each other bit by bit, the widest first, and the rows follow each other bit by bit:
 * a row does not begin at a word. A symbol is the index of the bin within its feature. When
 * the page has missing values, the largest symbol of a feature (its mask) is the missing
 * value.
 */
struct EllpackField {
  /** @brief The first bin of the feature among the bins of all features. */
  std::uint32_t first_bin;
  /** @brief The mask of the symbol. */
  std::uint32_t mask;
  /** @brief The first bit of the symbol within the row. */
  std::uint32_t offset;
  /**
   * @brief Whether the symbol continues into the next word in some row. The first bit of a
   *        symbol within a word takes the values `offset % g + k * g`, where g is the greatest
   *        common divisor of the row bits and the word bits: a symbol that fits between two
   *        multiples of g never continues into the next word. With rows of whole bytes, the
   *        symbols that lie inside a byte are such symbols.
   */
  std::uint32_t two_words;

  /**
   * @brief Read the symbol from the words of an iterator. The buffer ends with a padding
   *        word, the word after the one in which a symbol begins can always be read.
   *
   * @param ridx     Row index local to the page.
   * @param row_bits The number of bits of a row.
   */
  template <typename IterT>
  [[nodiscard]] XGBOOST_DEVICE std::uint32_t Read(IterT const& iter, std::uint32_t ridx,
                                                  std::uint32_t row_bits) const {
    auto bit = static_cast<std::uint64_t>(ridx) * row_bits + this->offset;
    auto idx = bit >> 5;
    auto shift = static_cast<std::uint32_t>(bit) & 31u;
    auto symbol = iter.Word(idx) >> shift;
    if (this->two_words != 0) {
      // Shifted in two steps, the shift is zero when the symbol begins at the word.
      symbol |= (iter.Word(idx + 1) << 1) << (31u - shift);
    }
    return symbol & this->mask;
  }
};
static_assert(sizeof(EllpackField) == 4 * sizeof(std::uint32_t));

/**
 * @brief The layout of the rows of a dense ELLPACK. It depends only on the cuts and on
 *        whether the data has missing values, so the pages of a DMatrix share it.
 */
struct EllpackLayout {
  /** @brief The field of every feature. */
  std::vector<EllpackField> fields;
  /** @brief A copy of the fields on the device of the page. */
  dh::device_vector<EllpackField> d_fields;
  /** @brief The number of bits in a row. */
  std::uint32_t row_bits{0};

  /** @brief The fields on the device for a CUDA context, on the host for a CPU context. */
  [[nodiscard]] EllpackField const* Fields(Context const* ctx) const {
    if (ctx->IsCUDA()) {
      CHECK_EQ(this->d_fields.size(), this->fields.size());
      return this->d_fields.data().get();
    }
    return this->fields.data();
  }
};

/**
 * @brief Struct for accessing and manipulating an ELLPACK matrix on the device.
 *
 * Does not own the underlying memory and may be trivially copied into kernels.
 */
template <typename IterT>
struct EllpackAccessorImpl {
 private:
  /**
   * @brief Stores the null value and whether the matrix is dense. The `IsDense` is stored in the
   * first bit of this value.
   */
  bst_idx_t null_value_;

  constexpr static auto Ind() { return static_cast<bst_idx_t>(1); }
  constexpr static std::size_t NullShift() { return sizeof(null_value_) * 8 - Ind(); }

 public:
  using IterType = IterT;

 public:
  /** @brief Row length for ELLPACK, equal to number of features when the data is dense. */
  bst_idx_t row_stride;
  /** @brief Starting index of the rows. Used for external memory. */
  bst_idx_t base_rowid;
  /** @brief Number of rows in this batch. */
  bst_idx_t n_rows;
  /** @brief Number of features in this page. */
  bst_feature_t n_features;
  /** @brief Acessor for the gradient index. */
  IterType gidx_iter;
  /** @brief The fields of the features for the dense layout, null for the sparse layout. */
  EllpackField const* fields{nullptr};
  /** @brief The number of bits in a row of the dense layout. */
  std::uint32_t row_bits{0};
  /** @brief Histogram cut pointers. Size equals to (number of features + 1). */
  std::uint32_t const* feature_segments;
  /** @brief Histogram cut values. Size equals to (bins per feature * number of features). */
  common::Span<const float> gidx_fvalue_map;
  /** @brief Type of each feature, categorical or numerical. */
  common::Span<const FeatureType> feature_types;

  EllpackAccessorImpl() = delete;
  EllpackAccessorImpl(Context const* ctx, std::shared_ptr<const common::HistogramCuts> cuts,
                      bst_idx_t row_stride, bst_idx_t base_rowid, bst_idx_t n_rows,
                      IterType gidx_iter, bst_idx_t null_value, bool is_dense,
                      common::Span<FeatureType const> feature_types, EllpackLayout const* layout)
      : null_value_{null_value},
        row_stride{row_stride},
        base_rowid{base_rowid},
        n_rows{n_rows},
        n_features{cuts->NumFeatures()},
        gidx_iter{gidx_iter},
        feature_types{feature_types} {
    CHECK_EQ(layout != nullptr, this->IsDenseCompressed());
    if (layout != nullptr) {
      this->fields = layout->Fields(ctx);
      this->row_bits = layout->row_bits;
    }
    if (ctx->IsCUDA()) {
      gidx_fvalue_map = cuts->cut_values_.ConstDeviceSpan();
      feature_segments = cuts->cut_ptrs_.ConstDevicePointer();
    } else {
      gidx_fvalue_map = cuts->cut_values_.ConstHostSpan();
      feature_segments = cuts->cut_ptrs_.ConstHostPointer();
    }

    if (is_dense) {
      static_assert(NullShift() == 63);
      CHECK(!IsDense());
      this->null_value_ |= (Ind() << NullShift());
    }
  }

  [[nodiscard]] XGBOOST_HOST_DEV_INLINE bool IsDense() const {
    return (this->null_value_ >> NullShift()) != 0;
  }
  [[nodiscard]] XGBOOST_HOST_DEV_INLINE bool IsDenseCompressed() const {
    return this->row_stride == this->NumFeatures();
  }
  /**
   * @brief Given a row index and a feature index, returns the corresponding bin index.
   *
   * Uses binary search for look up.
   *
   * @tparam global_ridx Whether the row index is global to all ellpack batches or it's
   *                     local to the current batch.
   *
   * @return -1 if it's a missing value.
   */
  template <bool global_ridx = true>
  [[nodiscard]] __device__ bst_bin_t GetBinIndex(bst_idx_t ridx, std::size_t fidx) const {
    if (global_ridx) {
      ridx -= base_rowid;
    }
    auto row_begin = row_stride * ridx;
    if (!this->IsDenseCompressed()) {
      // binary search returns -1 if it's missing
      auto row_end = row_begin + row_stride;
      bst_bin_t gidx = common::BinarySearchBin(row_begin, row_end, gidx_iter,
                                               feature_segments[fidx], feature_segments[fidx + 1]);
      return gidx;
    }
    // Dense ellpack
    auto const field = this->fields[fidx];
    auto symbol = field.Read(this->gidx_iter, static_cast<std::uint32_t>(ridx), this->row_bits);
    if (!this->IsDense() && symbol == field.mask) {
      // Missing value in a dense ellpack
      return -1;
    }
    return static_cast<bst_bin_t>(symbol + field.first_bin);
  }
  /**
   * @brief Read the symbol of an entry given its position within a row.
   *
   * @param ridx Row index local to the page.
   * @param idx  The feature for the dense layout, the index of the entry within the padded
   *             row for the sparse layout.
   *
   * @return The bin within the feature for the dense layout, the bin among the bins of all
   *         features for the sparse layout. The null value if the entry is missing.
   */
  [[nodiscard]] XGBOOST_DEVICE bst_bin_t GetSymbol(bst_idx_t ridx, std::size_t idx) const {
    if (!this->IsDenseCompressed()) {
      return gidx_iter[ridx * row_stride + idx];
    }
    auto const field = this->fields[idx];
    auto symbol = field.Read(this->gidx_iter, static_cast<std::uint32_t>(ridx), this->row_bits);
    if (!this->IsDense() && symbol == field.mask) {
      return static_cast<bst_bin_t>(this->NullValue());
    }
    return static_cast<bst_bin_t>(symbol);
  }
  /**
   * @brief Find a bin to place the value in. Used during construction of the Ellpack.
   */
  template <bool is_cat>
  [[nodiscard]] __device__ bst_bin_t SearchBin(float value, std::size_t fidx) const {
    auto beg = feature_segments[fidx];
    auto end = feature_segments[fidx + 1];
    bst_bin_t gidx = 0;
    if (is_cat) {
      auto it = dh::MakeTransformIterator<bst_cat_t>(gidx_fvalue_map.cbegin(),
                                                     [](float v) { return common::AsCat(v); });
      gidx = thrust::lower_bound(thrust::seq, it + beg, it + end, common::AsCat(value)) - it;
    } else {
      auto it = thrust::upper_bound(thrust::seq, gidx_fvalue_map.cbegin() + beg,
                                    gidx_fvalue_map.cbegin() + end, value);
      gidx = it - gidx_fvalue_map.cbegin();
    }

    if (gidx == static_cast<bst_bin_t>(end)) {
      gidx -= 1;
    }
    return gidx;
  }

  [[nodiscard]] __device__ float GetFvalue(bst_idx_t ridx, size_t fidx) const {
    auto gidx = GetBinIndex(ridx, fidx);
    if (gidx == -1) {
      return std::numeric_limits<float>::quiet_NaN();
    }
    return gidx_fvalue_map[gidx];
  }
  [[nodiscard]] XGBOOST_HOST_DEV_INLINE bst_idx_t NullValue() const {
    return this->null_value_ & ((Ind() << NullShift()) - Ind());
  }
  /** @brief The (average, for the dense layout) number of bits of an entry. */
  [[nodiscard]] XGBOOST_HOST_DEV_INLINE std::uint32_t SymbolBits() const {
    if (this->IsDenseCompressed() && this->n_features != 0) {
      auto bits = this->row_bits / this->n_features;
      return bits == 0 ? 1u : bits;
    }
    return this->gidx_iter.SymbolBits();
  }
  [[nodiscard]] XGBOOST_HOST_DEV_INLINE bst_idx_t NumBins() const { return gidx_fvalue_map.size(); }
  [[nodiscard]] XGBOOST_HOST_DEV_INLINE bst_idx_t NumRows() const { return n_rows; }
  [[nodiscard]] XGBOOST_HOST_DEV_INLINE size_t NumFeatures() const { return n_features; }
};

using EllpackDeviceAccessor = EllpackAccessorImpl<common::CompressedIterator<std::uint32_t>>;

using DoubleEllpackAccessor = EllpackAccessorImpl<common::DoubleCompressedIter<std::uint32_t>>;

/**
 * @brief The ellpack accessor uses different graident index iterator to facilitate
 *        external memory training.
 */
using EllpackAccessor = std::variant<EllpackDeviceAccessor, DoubleEllpackAccessor>;

class GHistIndexMatrix;

/**
 * @brief This is either an Ellpack format matrix or a dense matrix.
 *
 * When there's no compression can be made by using ellpack, we use this structure as a
 * simple dense matrix. For dense matrix, we can provide extra compression by counting the
 * histogram bin for each feature instead of for the entire dataset.
 */
class EllpackPageImpl {
 public:
  /**
   * @brief Default constructor.
   *
   * This is used in the external memory case. An empty ELLPACK page is constructed with its content
   * set later by the reader.
   */
  EllpackPageImpl();

  /**
   * @brief Constructor from existing ellpack matrics.
   *
   * This is used in the sampling case. The ELLPACK page is constructed from an existing
   * Ellpack page and the given number of rows.
   */
  EllpackPageImpl(Context const* ctx, std::shared_ptr<common::HistogramCuts const> cuts,
                  bool is_dense, bst_idx_t row_stride, bst_idx_t n_rows);
  /**
   * @brief Constructor used for external memory with DMatrix.
   */
  EllpackPageImpl(Context const* ctx, std::shared_ptr<common::HistogramCuts const> cuts,
                  const SparsePage& page, bool is_dense, size_t row_stride,
                  common::Span<FeatureType const> feature_types);

  /**
   * @brief Constructor from an existing DMatrix.
   *
   * This is used in the in-memory case. The ELLPACK page is constructed from an existing DMatrix
   * in CSR format.
   */
  explicit EllpackPageImpl(Context const* ctx, DMatrix* dmat, const BatchParam& parm);
  /**
   * @brief Constructor for Quantile DMatrix using an adapter.
   */
  template <typename AdapterBatch>
  explicit EllpackPageImpl(Context const* ctx, AdapterBatch batch, float missing, bool is_dense,
                           common::Span<bst_idx_t const> row_counts_span,
                           common::Span<FeatureType const> feature_types, bst_idx_t row_stride,
                           bst_idx_t n_rows, std::shared_ptr<common::HistogramCuts const> cuts);
  /**
   * @brief Constructor from an existing CPU gradient index.
   */
  explicit EllpackPageImpl(Context const* ctx, GHistIndexMatrix const& page,
                           common::Span<FeatureType const> ft);

  EllpackPageImpl(EllpackPageImpl const& that) = delete;
  EllpackPageImpl& operator=(EllpackPageImpl const& that) = delete;

  EllpackPageImpl(EllpackPageImpl&& that) = default;
  EllpackPageImpl& operator=(EllpackPageImpl&& that) = default;

  ~EllpackPageImpl() noexcept(false);

  /**
   * @brief Copy the elements of the given ELLPACK page into this page.
   *
   * @param ctx The GPU context.
   * @param page The ELLPACK page to copy from.
   * @param offset The number of elements to skip before copying.
   * @returns The number of elements copied.
   */
  bst_idx_t Copy(Context const* ctx, EllpackPageImpl const* page, bst_idx_t offset);

  /** @return Number of instances in the page. */
  [[nodiscard]] bst_idx_t Size() const;

  /** @brief Set the base row id for this page. */
  void SetBaseRowId(std::size_t row_id) { base_rowid = row_id; }

  [[nodiscard]] common::HistogramCuts const& Cuts() const { return *cuts_; }
  [[nodiscard]] std::shared_ptr<common::HistogramCuts const> CutsShared() const { return cuts_; }
  void SetCuts(std::shared_ptr<common::HistogramCuts const> cuts);
  /**
   * @brief Fully dense, there's not a single missing value.
   */
  [[nodiscard]] bool IsDense() const { return this->is_dense; }
  /**
   * @brief Stored as a dense matrix, but there might be missing values.
   */
  [[nodiscard]] bool IsDenseCompressed() const {
    return this->cuts_->NumFeatures() == this->info.row_stride;
  }

  /** @return Estimation of memory cost of this page. */
  [[nodiscard]] std::size_t MemCostBytes() const;

  /**
   * @brief Return the total number of symbols (total number of bins plus 1 for not
   *        found).
   */
  [[nodiscard]] auto NumSymbols() const { return this->info.n_symbols; }
  void SetNumSymbols(bst_idx_t n_symbols) { this->info.n_symbols = n_symbols; }
  /**
   * @brief Get the value used to represent missing.
   */
  [[nodiscard]] bst_idx_t NullValue() const {
    return this->IsDense() ? this->NumSymbols() : this->NumSymbols() - 1;
  }
  /**
   * @brief Copy basic shape from another page.
   */
  void CopyInfo(EllpackPageImpl const* page) {
    CHECK_NE(this, page);
    this->n_rows = page->Size();
    this->is_dense = page->IsDense();
    this->info.row_stride = page->info.row_stride;
    this->SetBaseRowId(page->base_rowid);
    this->SetNumSymbols(page->NumSymbols());
    this->layout_ = page->layout_;
  }
  /**
   * @brief The layout of the rows if the page is stored as a dense matrix, null otherwise.
   */
  [[nodiscard]] EllpackLayout const* Layout() const { return this->layout_.get(); }
  /**
   * @brief Set the layout from the cuts and the shape of the page.
   */
  void InitLayout(Context const* ctx);
  /**
   * @brief Get an accessor backed by the device storage.
   */
  EllpackAccessor GetDeviceEllpack(Context const* ctx,
                                   common::Span<FeatureType const> feature_types = {}) const;
  /**
   * @brief Get an accessor backed by the host storage.
   *
   * @param h_gidx_buffer A buffer used as the backing storage of the accessor.
   *
   * @return An accessor variant.
   */
  EllpackAccessor GetHostEllpack(Context const* ctx,
                                 std::vector<common::CompressedByteT>* h_gidx_buffer,
                                 common::Span<FeatureType const> feature_types = {}) const;
  /**
   * @brief Vistor pattern.
   *
   * @param fn A callable that accepts both variants of the ellpack accessor.
   *
   * @return An accessor variant.
   */
  template <typename Fn>
  decltype(auto) Visit(Context const* ctx, common::Span<FeatureType const> feature_types,
                       Fn&& fn) const {
    auto acc = this->GetDeviceEllpack(ctx, feature_types);
    return std::visit(std::forward<Fn>(fn), acc);
  }
  /**
   * @brief Vistor pattern with a host accessor.
   *
   * @param h_gidx_buffer A buffer used as the backing storage of the accessor.
   * @param fn A callable that accepts both variants of the ellpack accessor.
   */
  template <typename Fn>
  decltype(auto) VisitOnHost(Context const* ctx,
                             std::vector<common::CompressedByteT>* h_gidx_buffer,
                             common::Span<FeatureType const> feature_types, Fn&& fn) const {
    auto acc = this->GetHostEllpack(ctx, h_gidx_buffer, feature_types);
    return std::visit(std::forward<Fn>(fn), acc);
  }
  // helper for visit that doesn't need the raw data.
  template <typename Fn>
  decltype(auto) VisitOnHost(Context const* ctx, Fn&& fn) const {
    common::Span<FeatureType const> feature_types;
    std::vector<common::CompressedByteT> h_gidx_buffer;
    auto acc = this->GetHostEllpack(ctx, &h_gidx_buffer, feature_types);
    return std::visit(std::forward<Fn>(fn), acc);
  }
  /**
   * @brief Calculate the number of non-missing values.
   */
  [[nodiscard]] bst_idx_t NumNonMissing(Context const* ctx,
                                        common::Span<FeatureType const> feature_types) const;

 private:
  /**
   * @brief Compress a single page of CSR data into ELLPACK.
   *
   * @param row_batch The CSR page.
   */
  void CreateHistIndices(Context const* ctx, const SparsePage& row_batch,
                         common::Span<FeatureType const> feature_types);
  /**
   * @brief Initialize the buffer to store compressed features.
   */
  void InitCompressedData(Context const* ctx);

  std::shared_ptr<common::HistogramCuts const> cuts_;
  std::shared_ptr<EllpackLayout const> layout_;

 public:
  bool is_dense{false};

  bst_idx_t base_rowid{0};
  bst_idx_t n_rows{0};
  /**
   * @brief Index of the gradient histogram, which is stored in ELLPACK format.
   *
   * This can be backed by various storage types.
   */
  common::RefResourceView<common::CompressedByteT> gidx_buffer;
  /**
   * @brief Second buffer. Used for external memory where we might have a part of the
   * cache in device and another part of the cache in host.
   *
   * This buffer is optional. It must be on device if not empty.
   */
  common::RefResourceView<common::CompressedByteT const> d_gidx_buffer;
  /**
   * @brief Compression infomation.
   */
  struct Info {
    /** @brief Row length for ELLPACK. */
    bst_idx_t row_stride{0};
    /** @brief The number of unique bins including missing. */
    bst_idx_t n_symbols{0};
  } info;

 private:
  common::Monitor monitor_;
};

[[nodiscard]] inline bst_idx_t GetRowStride(DMatrix* dmat) {
  if (dmat->IsDense()) {
    return dmat->Info().num_col_;
  }

  bst_idx_t row_stride = 0;
  for (const auto& batch : dmat->GetBatches<SparsePage>()) {
    const auto& row_offset = batch.offset.ConstHostVector();
    for (auto i = 1ull; i < row_offset.size(); i++) {
      row_stride = std::max(row_stride, static_cast<size_t>(row_offset[i] - row_offset[i - 1]));
    }
  }
  return row_stride;
}

[[nodiscard]] EllpackPageImpl::Info CalcNumSymbols(
    Context const* ctx, bst_idx_t row_stride, bool is_dense,
    std::shared_ptr<common::HistogramCuts const> cuts);

/**
 * @brief Make the layout of the rows of a dense ELLPACK.
 *
 * @param ctx The fields are copied to its device if it's a CUDA context.
 *
 * @return Null if the data is stored in the sparse layout.
 */
[[nodiscard]] std::shared_ptr<EllpackLayout const> MakeEllpackLayout(
    Context const* ctx, common::HistogramCuts const& cuts, bst_idx_t row_stride, bool is_dense);

/**
 * @brief The size of the buffer of an ELLPACK page in bytes.
 *
 * @param layout The layout of the rows, null for the sparse layout.
 */
[[nodiscard]] std::size_t EllpackBufferBytes(EllpackLayout const* layout,
                                             EllpackPageImpl::Info const& info, bst_idx_t n_rows);
}  // namespace xgboost

#endif  // XGBOOST_DATA_ELLPACK_PAGE_CUH_
