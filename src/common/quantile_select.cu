/**
 * Copyright 2026, XGBoost contributors
 * @brief Multiselection for GPU adapter and CSR windows.
 */
#include <thrust/binary_search.h>
#include <thrust/scan.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cub/block/block_discontinuity.cuh>
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/util_type.cuh>  // for Traits
#include <cuda/std/bit>       // for bit_cast
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

#include "../data/device_adapter.cuh"
#include "algorithm.cuh"
#include "deterministic.cuh"
#include "hist_util.cuh"

namespace xgboost::common::detail {
namespace {
using Key = std::uint32_t;
using Mass = std::uint64_t;
constexpr std::size_t kWorkspace = 64U << 20;
constexpr int kThreads = 256;
constexpr int kWarp = 32;
constexpr int kItems = 4;

enum ColumnClass : int { kWarpSort, kBlockSort, kRadixSelect };

// Classify whole columns by the number of elements that fit in local storage.
constexpr ColumnClass Classify(std::size_t count) {
  if (count > kThreads * kItems) {
    return kRadixSelect;
  }
  return count > kWarp * kItems ? kBlockSort : kWarpSort;
}

// fixme: reuse it with radix select
template <typename T>
__device__ auto ToOrderedKey(T value) {
  using Traits = cub::Traits<T>;
  using Bits = typename Traits::UnsignedBits;
  auto bits = cuda::std::bit_cast<Bits>(value == T{0.0} ? T{0.0} : value);
  return Traits::TwiddleIn(bits);
}

template <typename T>
__device__ auto FromOrderedKey(typename cub::Traits<T>::UnsignedBits key) {
  return cuda::std::bit_cast<T>(cub::Traits<T>::TwiddleOut(key));
}

// The rank grid can be replaced independently of either selection kernel.
// Interior queries must be nondecreasing zero-based ranks in [0, total).
struct UniformRanks {
  Mass total;
  unsigned slots;

  __device__ Mass operator()(unsigned j) const {
    // Compute floor(j * total / d) without overflowing the product.
    auto d = slots - 1;
    return j * (total / d) + j * (total % d) / d;
  }
};

// Apply the same selection rule to a radix prefix or a run of sorted values.
// One match suffices even when many queries fall in the same rank interval.
template <typename Grid>
struct SummaryQueries {
  Grid ranks;
  unsigned occupied;
  bool keep_all;

  __device__ bool Select(unsigned ordinal, Mass lower, Mass upper) const {
    if (keep_all || ordinal == 0 || ordinal + 1 == occupied) {
      return true;  // Preserve the observed endpoints even with zero weight.
    }
    if (lower == upper) {
      return false;
    }
    // Find the first interior rank >= lower and check whether it is in [lower, upper).
    unsigned first = 1, end = ranks.slots - 1;
    while (first < end) {
      auto mid = first + (end - first) / 2;
      if (ranks(mid) < lower) {
        first = mid + 1;
      } else {
        end = mid;
      }
    }
    return first < ranks.slots - 1 && ranks(first) < upper;
  }
};

struct SummaryPolicy {
  unsigned max_bin;

  __device__ bool KeepAll(unsigned rows, unsigned distinct, unsigned slots) const {
    return rows <= slots || distinct <= max_bin;
  }

  __device__ auto Queries(Mass total, unsigned slots, unsigned occupied, bool keep_all) const {
    return SummaryQueries<UniformRanks>{{total, slots}, occupied, keep_all};
  }
};

struct Column {
  FloatQuantiser quantiser;
  bool zero_weight;

  // A nonempty zero-weight column has no weighted quantiles. Choose its support
  // by row count, but never introduce artificial mass when merging windows.
  __device__ Mass Encode(float w) const { return zero_weight ? 1 : quantiser.ToFixedPoint(w); }

  __device__ SketchEntry Entry(Mass lower, Mass upper, Key key) const {
    if (zero_weight) {
      return {0, 0, 0, FromOrderedKey<float>(key)};
    }
    return SketchEntry(quantiser.ToFloatingPoint(lower), quantiser.ToFloatingPoint(upper),
                       quantiser.ToFloatingPoint(upper - lower), FromOrderedKey<float>(key));
  }
};

__device__ Column MakeColumn(double total, std::size_t rows, bool weighted) {
  FloatQuantiser quantiser{total, rows};
  if (!weighted) {
    quantiser.to_floating_point = 1.0;
  }
  return {quantiser, total == 0};
}

// Row offsets are page-relative. Only the entries in [begin, end) need to be
// resident, even when the window cuts through the first or last row.
struct Csr {
  Span<Entry const> entries;
  Span<bst_idx_t const> offsets;
  Span<bst_feature_t const> inverse;
  Span<double const> totals;
  unsigned* cursors{nullptr};
};

template <typename Batch>
struct Window {
  Batch batch;
  Span<float const> weights;
  Span<bst_feature_t const> features;
  data::IsValidFunctor valid;
  std::size_t begin, end, cols, rows;

  __device__ bst_feature_t Feature(std::size_t col) const {
    return features.empty() ? col : features[col];
  }

  // A sliding window can start and finish partway through a row.
  [[nodiscard]] __device__ bool Read(std::size_t row, std::size_t col, float* value,
                                     float* weight) const {
    col = Feature(col);
    row += begin / cols + (col < begin % cols);
    if (row * cols + col >= end) {
      return false;
    }
    *value = batch.GetElement(row, col);
    if (!valid(*value)) {
      return false;
    }
    *weight = weights.empty() ? 1.0f : weights[row - begin / cols];
    return true;
  }
};

// Search once per sorted row and feature tile. Assign a warp to wide rows and
// a single thread to short ones. Empty rows and absent features generate no work.
template <typename Fn>
void Visit(curt::StreamRef stream, Window<Csr> input, std::size_t first, std::size_t width, Fn fn) {
  auto lanes = width >= kWarp && input.batch.entries.size() >= 16 * input.rows ? kWarp : 1;
  dh::LaunchN<1>(input.rows * lanes, stream, [=] __device__(std::size_t i) {
    auto row = i / lanes;
    auto lane = i % lanes;
    auto const& page = input.batch;
    auto start = max(page.offsets[row], static_cast<bst_idx_t>(input.begin)) - input.begin;
    auto end = min(page.offsets[row + 1], static_cast<bst_idx_t>(input.end)) - input.begin;
    auto lo = input.Feature(first);
    auto hi = input.Feature(first + width - 1);
    if (lane == 0 && lo != 0) {
      auto last = end;
      while (start < last) {
        auto mid = start + (last - start) / 2;
        if (page.entries[mid].index < lo) {
          start = mid + 1;
        } else {
          last = mid;
        }
      }
    }
    if (lanes == kWarp) {
      start = __shfl_sync(0xffffffffU, start, 0);
    }
    float weight = input.weights.empty() ? 1.0f : input.weights[row];
    for (auto j = start + lane; j < end; j += lanes) {
      auto e = page.entries[j];
      if (e.index > hi) {
        break;
      }
      auto col = input.features.empty() ? e.index : page.inverse[e.index];
      // The ID range can overlap other classes. Verify the forward mapping.
      if (col >= first && col < first + width && input.Feature(col) == e.index) {
        fn(col - first, e.fvalue, weight);
      }
    }
  });
}

template <typename Batch, typename Fn>
void Visit(curt::StreamRef stream, Window<Batch> input, std::size_t first, std::size_t width,
           Fn fn) {
  dh::LaunchN(width * input.rows, stream, [=] __device__(std::size_t i) {
    constexpr bool kRowMajor = std::is_same_v<Batch, data::CupyAdapterBatch>;
    auto col = kRowMajor ? i % width : i / input.rows;
    auto row = kRowMajor ? i / width : i % input.rows;
    float value, weight;
    if (input.Read(row, first + col, &value, &weight)) {
      fn(col, value, weight);
    }
  });
}

// Prefix sums in execution order. A CSR column has one candidate per entry
// but needs at most the window's summary budget in output slots.
struct ColumnOffset {
  unsigned rows, slots;
};

struct Output {
  SketchEntry* entries;
  ColumnOffset const* offsets;
  bst_idx_t* sizes;
  Span<bst_feature_t const> features;
  unsigned stride;  // Dense columns have a uniform summary budget.

  __device__ SketchEntry* Data(std::size_t col) const {
    return entries + (offsets ? offsets[col].slots : col * stride);
  }
  __device__ void SetSize(unsigned col, unsigned size) const {
    sizes[features.empty() ? col : features[col]] = size;
  }
  __device__ unsigned Size(std::size_t col) const {
    return offsets ? offsets[col + 1].slots - offsets[col].slots : stride;
  }
  Output Slice(std::size_t first) const {
    auto result = *this;
    if (offsets) {
      result.offsets += first;
    } else {
      result.entries += first * stride;
    }
    if (features.empty()) {
      result.sizes += first;
    } else {
      result.features = features.subspan(first);
    }
    return result;
  }
};

// Process one byte at the root, then four bits per active prefix. The smaller
// radix bounds the histogram to 16 cells per summary slot, even in the last pass.
constexpr int kRootShift = 24;
constexpr int kDigitBits = 4;
static_assert(kThreads == 1 << (32 - kRootShift));
constexpr unsigned kRadix = 1U << kDigitBits;

// All queries in a prefix share its global rank offset. Each level stores the
// selected prefixes in key order, so we can look up a row without moving it.
struct Prefix {
  Mass lower;
  Key key;
};

struct Frontier {
  Mass total;
  unsigned size, rows;
  bool keep_all;
};

struct Counts {
  unsigned count;
  __device__ Mass GetMass() const { return count; }
};

struct WeightedCounts : Counts {
  Mass mass;
  __device__ Mass GetMass() const { return mass; }
};

template <bool weighted>
using Cell = std::conditional_t<weighted, WeightedCounts, Counts>;

template <bool weighted>
struct Workspace {
  unsigned slots, cells;
  Column* columns;
  Frontier* frontier;
  Cell<weighted>* hist;
  Prefix* current;
  Prefix* next;

  __device__ Cell<weighted>* Lookup(unsigned col, Key key, int shift) const {
    auto bins = hist + col * cells;
    if (shift == kRootShift) {
      return bins + (key >> shift);
    }
    auto parents = current + col * slots;
    auto n = frontier[col].size;
    auto prefix = key >> (shift + kDigitBits);
    auto keys = dh::MakeTransformIterator<Key>(parents, [] __device__(Prefix p) { return p.key; });
    auto i = thrust::lower_bound(thrust::seq, keys, keys + n, prefix) - keys;
    if (i == n || parents[i].key != prefix) {
      return nullptr;
    }
    return bins + i * kRadix + ((key >> shift) & (kRadix - 1));
  }
};

// One block per column. Children of a parent are consecutive, with each group
// of 16 wholly inside a warp. A block scan packs surviving children in order.
template <bool weighted>
__global__ void SelectPrefixes(Workspace<weighted> ws, int shift, SummaryPolicy policy,
                               Output out) {
  auto col = blockIdx.x;
  auto bins = ws.hist + col * ws.cells;
  auto parents = ws.current + col * ws.slots;
  auto children = ws.next + col * ws.slots;
  auto slots = out.Size(col);
  bool root = shift == kRootShift;
  auto state = ws.frontier[col];
  auto n = root ? kThreads : state.size * kRadix;
  if (n == 0) {
    return;  // An empty root already recorded a size of zero.
  }
  using Scan = cub::BlockScan<unsigned, kThreads>;
  using MassScan = cub::BlockScan<Mass, kThreads>;
  __shared__ union {
    typename Scan::TempStorage scan;
    typename MassScan::TempStorage mass;
  } temp;

  // Occupancy is independent of weight. It determines whether we can still
  // keep every value, and identifies the two endpoints even at zero weight.
  unsigned occupied = 0;
  for (unsigned begin = 0; begin < n; begin += kThreads) {
    auto i = begin + threadIdx.x;
    occupied += __syncthreads_count(i < n && bins[i].count != 0);
  }

  // After dropping prefixes we cannot switch back to keeping all values.
  if (!root) {
    state.keep_all &= policy.KeepAll(state.rows, occupied, slots);
  }
  unsigned seen = 0, selected = 0;
  for (unsigned begin = 0; begin < n; begin += kThreads) {
    auto i = begin + threadIdx.x;
    auto bin = i < n ? bins[i] : Cell<weighted>{};
    unsigned ordinal, count;
    Scan(temp.scan).ExclusiveSum(static_cast<unsigned>(bin.count != 0), ordinal, count);
    __syncthreads();
    ordinal += seen;
    seen += count;

    Mass lower;
    Key key;
    if (root) {
      unsigned offset;
      Scan(temp.scan).ExclusiveSum(bin.count, offset, state.rows);
      __syncthreads();
      MassScan(temp.mass).ExclusiveSum(bin.GetMass(), lower, state.total);
      __syncthreads();
      state.keep_all = policy.KeepAll(state.rows, occupied, slots);
      key = i;
    } else {
      // Scan only siblings. Adding the parent's lower rank accounts for all
      // mass discarded on earlier passes, including gaps between parents.
      Mass sum = bin.GetMass();
      for (unsigned stride = 1; stride < kRadix; stride *= 2) {
        auto v = __shfl_up_sync(0xffffffffU, sum, stride, kRadix);
        if (threadIdx.x % kRadix >= stride) {
          sum += v;
        }
      }
      auto parent = i < n ? parents[i / kRadix] : Prefix{};
      lower = parent.lower + sum - bin.GetMass();
      key = (parent.key << kDigitBits) | (i % kRadix);
    }

    auto upper = lower + bin.GetMass();
    auto queries = policy.Queries(state.total, slots, occupied, state.keep_all);
    unsigned keep = bin.count && queries.Select(ordinal, lower, upper);
    unsigned offset, kept;
    Scan(temp.scan).ExclusiveSum(keep, offset, kept);
    __syncthreads();
    if (keep) {
      if (shift == 0) {
        out.Data(col)[selected + offset] = ws.columns[col].Entry(lower, upper, key);
      } else {
        children[selected + offset] = {lower, key};
      }
    }
    selected += kept;
  }
  if (threadIdx.x == 0) {
    state.size = selected;
    ws.frontier[col] = state;
    if (shift == 0 || selected == 0) {
      out.SetSize(col, selected);
    }
  }
}

template <bool weighted, typename Batch>
void RadixSelect(curt::StreamRef stream, Window<Batch> input, std::size_t first, unsigned width,
                 SummaryPolicy policy, double const* totals, Workspace<weighted> ws, Output out) {
  dh::LaunchN(width, stream, [=] __device__(std::size_t col) {
    ws.columns[col] = MakeColumn(weighted ? totals[col] : 1.0, input.rows, weighted);
    ws.frontier[col] = {};
  });
  auto launch = dh::LaunchKernel{width, kThreads, 0, stream};
  for (int shift = kRootShift; shift >= 0; shift -= kDigitBits) {
    dh::safe_cuda(cudaMemsetAsync(ws.hist, 0, width * ws.cells * sizeof(Cell<weighted>), stream));
    Visit(stream, input, first, width, [=] __device__(std::size_t col, float value, float weight) {
      if (auto bin = ws.Lookup(col, ToOrderedKey(value), shift)) {
        atomicAdd(&bin->count, 1U);
        if constexpr (weighted) {
          atomicAdd(&bin->mass, ws.columns[col].Encode(weight));
        }
      }
    });
    launch(SelectPrefixes<weighted>, ws, shift, policy, out);
    std::swap(ws.current, ws.next);
  }
}

// A short column fits in one block. Sort it once and query the complete runs
// of equal keys using exactly the same rank policy as the radix path.
template <int kBlockThreads, bool weighted>
__device__ unsigned SelectBlock(Column state, Key (&keys)[kItems], float (&weights)[kItems],
                                unsigned slots, SketchEntry* out, SummaryPolicy policy) {
  using Sort = cub::BlockRadixSort<Key, kBlockThreads, kItems,
                                   std::conditional_t<weighted, float, cub::NullType>>;
  using Scan = cub::BlockScan<Mass, kBlockThreads>;
  using Discontinuity = cub::BlockDiscontinuity<Key, kBlockThreads>;
  using Offsets = cub::BlockScan<unsigned, kBlockThreads>;
  __shared__ union {
    typename Sort::TempStorage sort;
    typename Scan::TempStorage scan;
    typename Discontinuity::TempStorage discontinuity;
    typename Offsets::TempStorage offsets;
  } temp;
  __shared__ Key sorted[kBlockThreads * kItems];
  __shared__ Mass prefix[kBlockThreads * kItems];

  if constexpr (weighted) {
    Sort(temp.sort).Sort(keys, weights);
  } else {
    Sort(temp.sort).Sort(keys);
  }
  __syncthreads();
  Mass sums[kItems];
  for (int i = 0; i < kItems; ++i) {
    sums[i] = weighted ? state.Encode(weights[i]) : 1;
  }
  Scan(temp.scan).InclusiveSum(sums, sums);
  __syncthreads();

  // Each run's tail carries its full cumulative mass. Exclude the padding run.
  unsigned tails[kItems], offsets[kItems], distinct;
  Discontinuity(temp.discontinuity).FlagTails(tails, keys, cuda::std::not_equal_to<Key>{});
  __syncthreads();
  for (int i = 0; i < kItems; ++i) {
    tails[i] &= keys[i] != ~0U;
  }
  Offsets(temp.offsets).ExclusiveSum(tails, offsets, distinct);
  unsigned rows = 0;
  for (int i = 0; i < kItems; ++i) {
    rows += __syncthreads_count(keys[i] != ~0U);
    if (tails[i]) {
      sorted[offsets[i]] = keys[i];
      prefix[offsets[i]] = sums[i];
    }
  }
  __syncthreads();
  if (!distinct) {
    return 0;
  }
  auto queries =
      policy.Queries(prefix[distinct - 1], slots, distinct, policy.KeepAll(rows, distinct, slots));
  unsigned selected = 0;
  for (unsigned begin = 0; begin < distinct; begin += kBlockThreads) {
    auto i = begin + threadIdx.x;
    auto lower = i > 0 && i < distinct ? prefix[i - 1] : 0;
    auto upper = i < distinct ? prefix[i] : 0;
    unsigned keep = i < distinct && queries.Select(i, lower, upper);
    unsigned offset, count;
    Offsets(temp.offsets).ExclusiveSum(keep, offset, count);
    __syncthreads();
    if (keep) {
      out[selected + offset] = state.Entry(lower, upper, sorted[i]);
    }
    selected += count;
  }
  return selected;
}

struct Pair {
  Key key;
  float weight;
};

template <bool weighted>
using Candidate = std::conditional_t<weighted, Pair, Key>;

// CSR columns must first be packed by feature. Dense columns can load directly.
template <int kBlockThreads, bool weighted, typename Batch>
__global__ void SortColumns(Window<Batch> input, unsigned first, Candidate<weighted> const* packed,
                            double const* totals, SummaryPolicy policy, Output out) {
  auto col = blockIdx.x;
  auto rows = input.rows;
  if constexpr (std::is_same_v<Batch, Csr>) {
    rows = out.offsets[col + 1].rows - out.offsets[col].rows;
    packed += out.offsets[col].rows - out.offsets[0].rows;
  }
  auto state = MakeColumn(weighted ? totals[col] : 1.0, rows, weighted);
  Key keys[kItems];
  float weights[kItems]{};
  for (int i = 0; i < kItems; ++i) {
    auto row = i * kBlockThreads + threadIdx.x;
    keys[i] = ~0U;
    if (row < rows) {
      if constexpr (std::is_same_v<Batch, Csr>) {
        if constexpr (weighted) {
          keys[i] = packed[row].key;
          weights[i] = packed[row].weight;
        } else {
          keys[i] = packed[row];
        }
      } else {
        float value;
        if (input.Read(row, first + col, &value, &weights[i])) {
          keys[i] = ToOrderedKey(value);
        }
      }
    }
  }
  auto n = SelectBlock<kBlockThreads, weighted>(state, keys, weights, out.Size(col), out.Data(col),
                                                policy);
  if (threadIdx.x == 0) {
    out.SetSize(col, n);
  }
}

template <typename Batch>
void WeightTotals(Context const* ctx, Window<Batch> input, std::size_t cols, double* totals) {
  auto cuctx = ctx->CUDACtx();
  auto stream = cuctx->Stream();
  auto rows = input.rows;
  // Each feature has its own scale. Missing entries contribute no weight.
  auto weight_it = dh::MakeTransformIterator<double>(
      dh::make_counting_iterator(std::size_t{0}), [=] __device__(std::size_t i) -> double {
        float value, weight;
        return input.Read(i % rows, i / rows, &value, &weight) ? weight : 0.0;
      });
  // Split long column reductions to keep narrow inputs parallel.
  auto chunks = DivRoundUp(rows, 2048);
  auto offsets = dh::MakeIndexTransformIter(
      [=] XGBOOST_DEVICE(std::size_t i) { return (i / chunks) * rows + (i % chunks) * 2048; });
  dh::CachingDeviceUVector<double> partial(cols * chunks);
  SegmentedSum(stream, weight_it, partial.data(), partial.size(), offsets, offsets + 1);
  auto segments =
      dh::MakeIndexTransformIter([=] XGBOOST_DEVICE(std::size_t i) { return i * chunks; });
  SegmentedSum(stream, partial.data(), totals, cols, segments, segments + 1);
}

void CheckTotals(Context const* ctx, double const* totals, std::size_t cols) {
  CHECK(AllOf(ctx->CUDACtx()->CTP(), totals, totals + cols, [] XGBOOST_DEVICE(double total) {
    return total >= 0 && total <= std::numeric_limits<float>::max();
  })) << "Sum of sketch weights exceeds the range of float.";
}

template <bool weighted, typename Batch>
void Numerical(Context const* ctx, Window<Batch> input, std::size_t cols, std::size_t capacity,
               SummaryPolicy policy, std::size_t budget, Span<ColumnOffset const> offsets,
               Output output) {
  auto stream = ctx->CUDACtx()->Stream();
  dh::CachingDeviceUVector<double> totals(weighted ? cols : 0);
  if constexpr (weighted) {
    if constexpr (std::is_same_v<Batch, Csr>) {
      auto out = totals.data();
      dh::LaunchN(cols, stream,
                  [=] __device__(std::size_t i) { out[i] = input.batch.totals[input.Feature(i)]; });
    } else {
      WeightTotals(ctx, input, cols, totals.data());
      CheckTotals(ctx, totals.data(), cols);
    }
  }
  if (Classify(capacity) == kRadixSelect) {
    auto slots = std::min(capacity, budget);
    auto cells = std::max<std::size_t>(kThreads, slots * kRadix);
    auto bytes = slots * 2 * sizeof(Prefix) + cells * sizeof(Cell<weighted>) + sizeof(Column) +
                 sizeof(Frontier);
    // A single feature can exceed the tile budget for large max_bin.
    auto width = std::clamp(kWorkspace / bytes, std::size_t{1}, cols);
    dh::CachingDeviceUVector<Column> columns(width);
    dh::CachingDeviceUVector<Frontier> frontier(width);
    dh::CachingDeviceUVector<Cell<weighted>> hist(width * cells);
    dh::CachingDeviceUVector<Prefix> prefixes(2 * width * slots);
    Workspace<weighted> ws{static_cast<unsigned>(slots),
                           static_cast<unsigned>(cells),
                           columns.data(),
                           frontier.data(),
                           hist.data(),
                           prefixes.data(),
                           prefixes.data() + width * slots};
    for (std::size_t first = 0; first < cols; first += width) {
      RadixSelect(stream, input, first, std::min(width, cols - first), policy,
                  weighted ? totals.data() + first : nullptr, ws, output.Slice(first));
    }
    return;
  }

  std::size_t n_candidates = 0;
  if constexpr (std::is_same_v<Batch, Csr>) {
    auto nnz = offsets.back().rows - offsets.front().rows;
    n_candidates = std::min<std::size_t>(nnz, kWorkspace / sizeof(Candidate<weighted>));
  }
  dh::CachingDeviceUVector<Candidate<weighted>> buffer(n_candidates);
  auto packed = buffer.data();
  for (std::size_t first = 0, end = 0; first < cols; first = end) {
    end = cols;
    auto out = output.Slice(first);
    if constexpr (std::is_same_v<Batch, Csr>) {
      auto limit = offsets[first].rows + n_candidates;
      auto last = std::upper_bound(offsets.begin() + first, offsets.end(), limit,
                                   [](std::size_t n, ColumnOffset ptr) { return n < ptr.rows; });
      end = last - offsets.begin() - 1;
      auto cursors = input.batch.cursors;
      dh::safe_cuda(cudaMemsetAsync(cursors, 0, (end - first) * sizeof(unsigned), stream));
      Visit(stream, input, first, end - first,
            [=] __device__(std::size_t col, float value, float weight) {
              auto pos = out.offsets[col].rows - out.offsets[0].rows + atomicAdd(cursors + col, 1U);
              auto& item = packed[pos];
              if constexpr (weighted) {
                item = {ToOrderedKey(value), weight};
              } else {
                item = ToOrderedKey(value);
              }
            });
    }
    auto n = static_cast<unsigned>(end - first);
    auto tile_totals = weighted ? totals.data() + first : nullptr;
    if (Classify(capacity) == kWarpSort) {
      auto launch = dh::LaunchKernel{n, kWarp, 0, stream};
      launch(SortColumns<kWarp, weighted, Batch>, input, static_cast<unsigned>(first), packed,
             tile_totals, policy, out);
    } else {
      auto launch = dh::LaunchKernel{n, kThreads, 0, stream};
      launch(SortColumns<kThreads, weighted, Batch>, input, static_cast<unsigned>(first), packed,
             tile_totals, policy, out);
    }
  }
}

__global__ void WriteCategories(Span<bst_feature_t const> features, Span<bst_idx_t const> offsets,
                                Span<unsigned const> words, Span<bst_idx_t const> ptr,
                                SketchEntry* out) {
  auto col = blockIdx.x;
  auto start = offsets[col] - offsets[0];
  auto n = offsets[col + 1] - offsets[col];
  auto dest = ptr[features[col]];
  using Scan = cub::BlockScan<unsigned, kThreads>;
  __shared__ typename Scan::TempStorage temp;
  unsigned count = 0;
  for (unsigned i = 0; i < n; i += kThreads) {
    auto j = i + threadIdx.x;
    auto word = j < n ? words[start + j] : 0U;
    unsigned offset, sum;
    Scan(temp).ExclusiveSum(__popc(word), offset, sum);
    __syncthreads();
    while (word) {
      auto value = j * 32 + __ffs(word) - 1;
      out[dest + count + offset++] = SketchEntry(0, 0, 0, value);
      word &= word - 1;
    }
    count += sum;
  }
}

__global__ void WriteNumerical(Span<bst_feature_t const> features, Output entries,
                               Span<bst_idx_t const> ptr, SketchEntry* out) {
  auto col = features.empty() ? blockIdx.x : features[blockIdx.x];
  for (auto i : dh::BlockStrideRange(ptr[col], ptr[col + 1])) {
    out[i] = entries.Data(blockIdx.x)[i - ptr[col]];
  }
}

// A feature needs at most 2 MiB of bitmap. When the entire set does not
// fit, replay each tile after the final output offsets become available.
template <typename Batch>
class Categories {
  Window<Batch> input_;
  dh::caching_device_vector<bst_idx_t> offsets_;
  dh::caching_device_vector<unsigned> words_;
  std::vector<Range1d> tiles_;

 public:
  explicit Categories(Window<Batch> input) : input_{input} {}

  // NVCC requires public access for methods containing extended device lambdas.
  void Fill(curt::StreamRef stream, Range1d tile, bst_idx_t* sizes) {
    auto offsets = dh::ToSpan(offsets_).subspan(tile.begin(), tile.Size() + 1);
    auto bits = dh::ToSpan(words_);
    if (bits.empty()) {
      return;
    }
    dh::safe_cuda(cudaMemsetAsync(bits.data(), 0, bits.size_bytes(), stream));
    auto features = input_.features.subspan(tile.begin(), tile.Size());
    Visit(stream, input_, tile.begin(), tile.Size(),
          [=] __device__(std::size_t col, float value, float) {
            auto id = AsCat(value);
            auto mask = 1U << (id % 32);
            auto old = atomicOr(&bits[offsets[col] - offsets[0] + id / 32], mask);
            if (sizes && !(old & mask)) {
              atomicAdd(&sizes[features[col]], bst_idx_t{1});
            }
          });
  }

  void Count(curt::StreamRef stream, bst_idx_t* sizes) {
    auto cols = input_.features.size();
    if (!cols) {
      return;
    }
    dh::caching_device_vector<unsigned> maxima(cols, 0);
    auto max_words = dh::ToSpan(maxima);
    Visit(stream, input_, 0, cols, [=] __device__(std::size_t col, float value, float) {
      unsigned n = InvalidCat(value) || value != floorf(value)
                       ? ~0U
                       : static_cast<unsigned>(AsCat(value) / 32 + 1);
      atomicMax(&max_words[col], n);
    });
    std::vector<unsigned> lengths(cols);
    dh::CopyDeviceSpanToVector(&lengths, max_words);
    stream.Sync();
    std::vector<bst_idx_t> offsets{0};
    std::size_t start = 0;
    constexpr auto kWords = kWorkspace / sizeof(unsigned);
    for (std::size_t i = 0; i < cols; ++i) {
      if (lengths[i] == ~0U) {
        InvalidCategory();
      }
      offsets.push_back(offsets.back() + lengths[i]);
      if (offsets.back() - offsets[start] > kWords) {
        tiles_.emplace_back(start, i);
        start = i;
      }
    }
    tiles_.emplace_back(start, cols);
    offsets_ = offsets;
    words_.resize(std::min<std::size_t>(kWords, offsets.back()));
    for (auto tile : tiles_) {
      this->Fill(stream, tile, sizes);
    }
  }

  void Write(curt::StreamRef stream, Span<bst_idx_t const> ptr, SketchEntry* out) {
    for (auto tile : tiles_) {
      if (tiles_.size() > 1) {
        this->Fill(stream, tile, nullptr);
      }
      auto launch = dh::LaunchKernel{static_cast<unsigned>(tile.Size()), kThreads, 0, stream};
      launch(WriteCategories, input_.features.subspan(tile.begin(), tile.Size()),
             dh::ToSpan(offsets_).subspan(tile.begin(), tile.Size() + 1), dh::ToSpan(words_), ptr,
             out);
    }
  }
};

template <typename Batch>
void Summarize(Context const* ctx, Window<Batch> input, bst_bin_t max_bin, SketchContainer* sketch,
               Span<unsigned const> counts = {}) {
  auto stream = ctx->CUDACtx()->Stream();
  auto types = sketch->FeatureTypes().ConstHostSpan();
  auto budget = SketchSummaryBudget(max_bin, input.rows);
  SummaryPolicy policy{static_cast<unsigned>(max_bin)};
  std::vector<bst_feature_t> numerical, categorical, index;
  std::vector<ColumnOffset> offsets;
  constexpr bool kSparse = std::is_same_v<Batch, Csr>;
  // Each class retains feature order for the sorted CSR row searches.
  struct Columns {
    std::size_t width{0}, max_rows{0};
  };
  std::array<Columns, kRadixSelect + 1> classes{};
  if constexpr (kSparse) {
    index.resize(input.cols);
    offsets.push_back({});
    for (auto kind : {kWarpSort, kBlockSort, kRadixSelect}) {
      auto& columns = classes[kind];
      for (bst_feature_t col = 0; col < input.cols; ++col) {
        auto n = counts[col];
        if (!n || Classify(n) != kind || IsCat(types, col)) {
          continue;
        }
        index[col] = columns.width++;
        numerical.push_back(col);
        columns.max_rows = std::max<std::size_t>(columns.max_rows, n);
        auto prev = offsets.back();
        offsets.push_back({prev.rows + n, prev.slots + std::min(n, static_cast<unsigned>(budget))});
      }
    }
  }
  if (sketch->HasCategorical()) {
    for (bst_feature_t col = 0; col < input.cols; ++col) {
      if (kSparse && !counts[col]) {
        continue;
      }
      if (IsCat(types, col)) {
        if constexpr (kSparse) {
          index[col] = categorical.size();
        }
        categorical.push_back(col);
      } else if constexpr (!kSparse) {
        numerical.push_back(col);
      }
    }
  }
  auto cols = kSparse || sketch->HasCategorical() ? numerical.size() : input.cols;
  if constexpr (!kSparse) {
    classes[Classify(input.rows)] = {cols, input.rows};
  }
  dh::caching_device_vector<bst_idx_t> cuts_ptr(input.cols + 1, 0);
  auto ptr = dh::ToSpan(cuts_ptr);
  dh::device_vector<SketchEntry> summary;
  {
    dh::caching_device_vector<bst_feature_t> num_ids(numerical), cat_ids(categorical),
        inverse(index);
    dh::caching_device_vector<ColumnOffset> d_offsets(offsets);
    if constexpr (kSparse) {
      input.batch.inverse = dh::ToSpan(inverse);
    }
    input.features = dh::ToSpan(cat_ids);
    Categories categories{input};
    categories.Count(stream, ptr.data());
    auto n_slots = kSparse ? offsets.back().slots : cols * budget;
    dh::CachingDeviceUVector<SketchEntry> entries(n_slots);
    auto ids = dh::ToSpan(num_ids);
    Output output{entries.data(), kSparse ? d_offsets.data().get() : nullptr, ptr.data(), ids,
                  static_cast<unsigned>(budget)};
    std::size_t first = 0;
    for (auto [n, max_rows] : classes) {
      if (!n) {
        continue;
      }
      input.features = ids.empty() ? Span<bst_feature_t const>{} : ids.subspan(first, n);
      auto rows = kSparse ? Span<ColumnOffset const>{offsets}.subspan(first, n + 1)
                          : Span<ColumnOffset const>{};
      auto out = output.Slice(first);
      if (input.weights.empty()) {
        Numerical<false>(ctx, input, n, max_rows, policy, budget, rows, out);
      } else {
        Numerical<true>(ctx, input, n, max_rows, policy, budget, rows, out);
      }
      first += n;
    }
    auto launch = dh::LaunchKernel{static_cast<unsigned>(cols), kThreads, 0, stream};
    thrust::exclusive_scan(ctx->CUDACtx()->CTP(), cuts_ptr.begin(), cuts_ptr.end(),
                           cuts_ptr.begin(), bst_idx_t{0});
    summary.resize(cuts_ptr.back());
    auto out = summary.data().get();
    launch(WriteNumerical, ids, output, ptr, out);
    categories.Write(stream, ptr, out);
  }
  sketch->PushSummary(ctx, dh::ToSpan(summary), ptr, input.rows);
}

// Expand group weights and apply clipped Hessians only for rows touched by
// this window. Plain per-row weights can be borrowed directly.
Span<float const> UnifyWeight(Context const* ctx, MetaInfo const& info, Span<float const> hessian,
                              std::size_t first, std::size_t rows,
                              dh::CachingDeviceUVector<float>* storage) {
  info.weights_.SetDevice(ctx->Device());
  auto weights = info.weights_.ConstDeviceSpan();
  bool grouped = !weights.empty() && info.IsRanking();
  if (!grouped && hessian.empty()) {
    return weights.empty() ? weights : weights.subspan(first, rows);
  }
  dh::caching_device_vector<bst_group_t> groups;
  if (grouped) {
    CHECK_EQ(weights.size() + 1, info.group_ptr_.size()) << error::GroupWeight();
    groups = info.group_ptr_;
  }
  auto group_ptr = dh::ToSpan(groups);
  storage->resize(rows);
  auto out = storage->data();
  dh::LaunchN(rows, ctx->CUDACtx()->Stream(), [=] __device__(std::size_t i) {
    auto row = first + i;
    auto idx = grouped ? dh::SegmentId(group_ptr, row) : row;
    auto w = weights.empty() ? 1.0f : weights[idx];
    // Custom objectives can supply negative Hessians.
    out[i] = hessian.empty() ? w : w * std::max(hessian[row], 0.0f);
  });
  return {out, rows};
}

// Determine the scale for each sparse feature without unordered floating-point
// addition. A first, conservative scale bounds every fixed-point partial sum.
// The resulting total determines the tighter scale used for selection.
void SparseStatistics(Context const* ctx, Window<Csr> input, Span<unsigned> counts,
                      Span<FeatureType const> types, double* totals) {
  auto stream = ctx->CUDACtx()->Stream();
  auto cols = input.cols;
  dh::caching_device_vector<unsigned> maxima(totals ? cols : 0, 0);
  auto max_weight = dh::ToSpan(maxima);
  Visit(stream, input, 0, cols, [=] __device__(std::size_t col, float, float w) {
    atomicAdd(&counts[col], 1U);
    if (totals && !IsCat(types, col)) {
      atomicMax(&max_weight[col], __float_as_uint(fabsf(w)));
    }
  });
  if (!totals) {
    return;
  }
  dh::CachingDeviceUVector<FloatQuantiser> scales(cols);
  dh::caching_device_vector<Mass> sums(cols, 0);
  auto quantisers = scales.data();
  auto accumulated = dh::ToSpan(sums);
  dh::LaunchN(cols, stream, [=] __device__(std::size_t col) {
    auto bound = static_cast<double>(__uint_as_float(max_weight[col])) * counts[col];
    quantisers[col] = FloatQuantiser{bound, counts[col]};
  });
  Visit(stream, input, 0, cols, [=] __device__(std::size_t col, float, float w) {
    if (!IsCat(types, col)) {
      atomicAdd(&accumulated[col], static_cast<Mass>(quantisers[col].ToFixedPoint(w)));
    }
  });
  dh::LaunchN(cols, stream, [=] __device__(std::size_t col) {
    totals[col] = quantisers[col].ToFloatingPoint(accumulated[col]);
  });
  CheckTotals(ctx, totals, cols);
}
}  // namespace

void MultiSelectSparse(Context const* ctx, SparsePage const& page, Range1d window,
                       MetaInfo const& info, Span<float const> hessian, bst_bin_t max_bin,
                       SketchContainer* sketch) {
  CHECK_LE(window.Size(), kSketchBatchNumElements);
  curt::SetDevice(ctx->Ordinal());
  auto cols = info.num_col_;
  auto begin = window.begin(), end = window.end();
  auto first = std::size_t{0}, last = page.Size();
  if (begin || end < page.data.Size()) {
    if (page.offset.DeviceCanRead() && page.offset.Device() == ctx->Device()) {
      auto ptr = page.offset.ConstDeviceSpan();
      auto policy = ctx->CUDACtx()->CTP();
      first =
          thrust::upper_bound(policy, ptr.data(), ptr.data() + ptr.size(), begin) - ptr.data() - 1;
      last = thrust::lower_bound(policy, ptr.data(), ptr.data() + ptr.size(), end) - ptr.data();
    } else {
      auto ptr = page.offset.ConstHostSpan();
      first = std::upper_bound(ptr.begin(), ptr.end(), begin) - ptr.begin() - 1;
      last = std::lower_bound(ptr.begin(), ptr.end(), end) - ptr.begin();
    }
  }
  // Borrow resident memory or stage just this window, including its row pointers.
  dh::device_vector<Entry> staged;
  dh::device_vector<bst_idx_t> row_ptr;
  Csr batch{};
  if (page.data.DeviceCanRead() && page.data.Device() == ctx->Device()) {
    batch.entries = page.data.ConstDeviceSpan().subspan(begin, window.Size());
  } else {
    auto data = page.data.ConstHostPointer();
    staged.assign(data + begin, data + end);
    batch.entries = dh::ToSpan(staged);
  }
  if (page.offset.DeviceCanRead() && page.offset.Device() == ctx->Device()) {
    batch.offsets = page.offset.ConstDeviceSpan().subspan(first, last - first + 1);
  } else {
    auto offsets = page.offset.ConstHostPointer();
    row_ptr.assign(offsets + first, offsets + last + 1);
    batch.offsets = dh::ToSpan(row_ptr);
  }
  dh::CachingDeviceUVector<float> expanded;
  auto weights = UnifyWeight(ctx, info, hessian, page.base_rowid + first, last - first, &expanded);
  if (!weights.empty()) {
    CHECK(AllOf(ctx->CUDACtx()->CTP(), weights.data(), weights.data() + weights.size(),
                [] XGBOOST_DEVICE(float w) { return w >= 0 && std::isfinite(w); }))
        << "Sketch weights must be finite and non-negative.";
  }
  Window<Csr> input{batch, weights, {}, data::IsValidFunctor{NAN}, begin, end, cols, last - first};
  dh::caching_device_vector<unsigned> counts(cols, 0);
  dh::CachingDeviceUVector<double> totals(weights.empty() ? 0 : cols);
  SparseStatistics(ctx, input, dh::ToSpan(counts), sketch->FeatureTypes().ConstDeviceSpan(),
                   weights.empty() ? nullptr : totals.data());
  input.batch.totals = {totals.data(), totals.size()};
  std::vector<unsigned> lengths(cols);
  dh::CopyDeviceSpanToVector(&lengths, dh::ToSpan(counts));
  ctx->CUDACtx()->Stream().Sync();
  // The host lengths now own the counts. Reuse the device storage for scatter cursors.
  input.batch.cursors = counts.data().get();
  Summarize(ctx, input, max_bin, sketch, lengths);
}

template <typename Batch>
void MultiSelect(Context const* ctx, Batch batch, Range1d window, float missing,
                 MetaInfo const& info, bst_bin_t max_bin, SketchContainer* sketch) {
  curt::SetDevice(ctx->Ordinal());
  CHECK_LE(window.Size(), kSketchBatchNumElements);
  auto cols = batch.NumCols();
  Window<Batch> input{batch,          {},           {},   data::IsValidFunctor{missing},
                      window.begin(), window.end(), cols, DivRoundUp(window.Size(), cols)};
  dh::CachingDeviceUVector<float> expanded;
  if (!info.IsRanking() && !info.weights_.Empty()) {
    CHECK_EQ(info.weights_.Size(), batch.NumRows());
  }
  auto first = window.begin() / cols;
  auto rows = DivRoundUp(window.end(), cols) - first;
  input.weights = UnifyWeight(ctx, info, {}, first, rows, &expanded);
  Summarize(ctx, input, max_bin, sketch);
}

#define XGBOOST_INSTANTIATE_MULTI_SELECT(Batch)                                                \
  template void MultiSelect(Context const*, Batch, Range1d, float, MetaInfo const&, bst_bin_t, \
                            SketchContainer*)
XGBOOST_INSTANTIATE_MULTI_SELECT(data::CupyAdapterBatch);
XGBOOST_INSTANTIATE_MULTI_SELECT(data::CudfAdapterBatch);
XGBOOST_INSTANTIATE_MULTI_SELECT(data::EncCudfAdapterBatch);
#undef XGBOOST_INSTANTIATE_MULTI_SELECT
}  // namespace xgboost::common::detail
