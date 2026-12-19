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
using Mass = unsigned long long;  // CUDA atomicAdd
constexpr std::size_t kWorkspace = 64U << 20;
constexpr int kThreads = 256;
constexpr int kWarp = 32;
constexpr int kItems = 4;

// Take the maximum over a tile so all its columns can use the same kernel.
enum NextStep : int { kDone, kFinishWarp, kFinishBlock, kRefine };

// A whole column and a refined interval have the same local storage limits.
XGBOOST_DEVICE constexpr NextStep StepFor(std::size_t count) {
  if (count > kThreads * kItems) {
    return kRefine;
  }
  return count > kWarp * kItems ? kFinishBlock : kFinishWarp;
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

// Interior ranks span the full mass, including both endpoint runs.
// Compute floor(j * total / d) without overflowing the product.
__device__ Mass Target(Mass total, int j, int d) { return j * (total / d) + j * (total % d) / d; }

struct Prefix {
  unsigned offset, width;
};

// Without weights, counts are also the ranks. Store no separate mass or weight.
struct Counts {
  Key lo, hi;
  unsigned count, occupied;
  __device__ Mass GetMass() const { return count; }
};

struct WeightedCounts : Counts {
  Mass mass;
  __device__ Mass GetMass() const { return mass; }
};

template <bool weighted>
using Cell = std::conditional_t<weighted, WeightedCounts, Counts>;

// One slot per query, sorted by key. Only the first query in an interval owns its rows.
struct Interval {
  Mass lower, upper;
  Key lo, hi;
  unsigned count, offset, width, cell;
};

struct Column {
  FloatQuantiser quantiser;
  Mass total;
  unsigned remaining;
  bool keep_all, zero_weight;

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
  return {quantiser, 0, 1, true, total == 0};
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
void Visit(curt::StreamRef stream, Window<Csr> input, std::size_t first, std::size_t width,
           std::size_t samples, Fn fn) {
  auto lanes = width >= kWarp && input.batch.entries.size() >= 16 * input.rows ? kWarp : 1;
  dh::LaunchN<1>(samples * lanes, stream, [=] __device__(std::size_t i) {
    auto row = (i / lanes) * input.rows / samples;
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
           std::size_t samples, Fn fn) {
  CHECK_EQ(samples, input.rows);
  dh::LaunchN(width * samples, stream, [=] __device__(std::size_t i) {
    constexpr bool kRowMajor = std::is_same_v<Batch, data::CupyAdapterBatch>;
    auto col = kRowMajor ? i % width : i / samples;
    auto row = kRowMajor ? i / width : i % samples;
    float value, weight;
    if (input.Read(row, first + col, &value, &weight)) {
      fn(col, value, weight);
    }
  });
}

// Stratified sampling determines only how many cells to give each high-bit prefix.
// Even unseen prefixes get a cell, so every input key has a destination.
template <int kBits, typename Batch>
__global__ void MakeDirectory(Window<Batch> input, std::size_t first, int cells,
                              Prefix* directory) {
  constexpr int kPrefixes = 1 << kBits;
  __shared__ unsigned counts[kPrefixes];
  using Scan = cub::BlockScan<unsigned, kThreads>;
  __shared__ typename Scan::TempStorage temp;
  if constexpr (std::is_same_v<Batch, Csr>) {
    // The first pass used the directory as temporary prefix counts.
    for (auto i : dh::BlockStrideRange(0, kPrefixes)) {
      counts[i] = directory[blockIdx.x * kPrefixes + i].width;
    }
  } else {
    dh::BlockFill(counts, kPrefixes, 0U);
    __syncthreads();
    auto samples = min(input.rows, std::size_t{16384});
    for (auto i : dh::BlockStrideRange(std::size_t{0}, samples)) {
      float value, weight;
      if (input.Read(i * input.rows / samples, first + blockIdx.x, &value, &weight)) {
        atomicAdd(counts + (ToOrderedKey(value) >> (32 - kBits)), 1U);
      }
    }
  }
  __syncthreads();
  constexpr int kItems = kPrefixes / kThreads;
  unsigned sizes[kItems], offsets[kItems], total;
  for (int i = 0; i < kItems; ++i) {
    sizes[i] = counts[threadIdx.x * kItems + i];
  }
  Scan(temp).ExclusiveSum(sizes, offsets, total);
  __syncthreads();
  for (auto& n : sizes) {
    n = total ? 1 + static_cast<std::size_t>(cells - kPrefixes) * n / total : cells / kPrefixes;
  }
  Scan(temp).ExclusiveSum(sizes, offsets);
  for (int i = 0; i < kItems; ++i) {
    directory[blockIdx.x * kPrefixes + threadIdx.x * kItems + i] = {offsets[i], sizes[i]};
  }
}

template <bool weighted>
struct Workspace {
  int slots, cells, bits;
  Column* columns;
  Prefix* directory;
  Cell<weighted>* hist;
  Interval* intervals;  // Null when the whole column is the implicit interval.

  __device__ int FirstCell(int col, Key key) const {
    auto p = directory[(col << bits) + (key >> (32 - bits))];
    return p.offset + __umulhi(key << bits, p.width);
  }

  __device__ Interval const* Find(int col, Key key) const {
    auto ranges = intervals + col * slots;
    auto it =
        dh::MakeTransformIterator<Key>(ranges, [] __device__(Interval const& a) { return a.hi; });
    auto j = thrust::lower_bound(thrust::seq, it, it + slots, key) - it;
    if (j == slots || key < ranges[j].lo || ranges[j].lo == ranges[j].hi) {
      return nullptr;
    }
    return ranges + j;
  }

  __device__ int SelectedCell(int col, Key key) const {
    auto interval = Find(col, key);
    return interval ? static_cast<int>(interval->cell) : -1;
  }

  __device__ Cell<weighted>* Lookup(int col, Key key, bool initial) const {
    auto bins = hist + col * cells;
    if (initial) {
      return bins + FirstCell(col, key);
    }
    auto interval = Find(col, key);
    if (!interval) {
      return nullptr;
    }
    auto a = *interval;
    auto span = a.hi - a.lo + 1;
    return bins + a.offset + static_cast<Mass>(key - a.lo) * a.width / span;
  }
};

// Retain the original bucket fields alongside cumulative mass and occupied-cell count.
struct Accumulate {
  template <typename T>
  XGBOOST_DEVICE T operator()(T const& left, T right) const {
    if constexpr (std::is_same_v<T, WeightedCounts>) {
      right.mass += left.mass;
    }
    right.count += left.count;
    right.occupied += left.occupied;
    return right;
  }
};

template <bool weighted>
__device__ void Select(Workspace<weighted> ws, int col, int j, bool initial, int max_bin) {
  auto bins = ws.hist + col * ws.cells;
  auto total = bins[ws.cells - 1];
  auto& state = ws.columns[col];
  if (!initial && !state.remaining) {
    return;
  }
  if (!total.occupied) {
    ws.intervals[col * ws.slots + j] = {};
    return;
  }
  auto keep_all = state.keep_all && (total.occupied <= static_cast<unsigned>(max_bin) ||
                                     total.count <= static_cast<unsigned>(ws.slots));
  int index;
  if (keep_all || j == 0 || j == ws.slots - 1) {
    // Select the observed endpoints even when they have zero mass. Pad unused
    // support slots with the last value for Compact.
    auto ordinal =
        keep_all || j == 0 ? min(static_cast<unsigned>(j), total.occupied - 1) : total.occupied - 1;
    auto it = dh::MakeTransformIterator<unsigned>(
        bins, [] __device__(Cell<weighted> const& c) { return c.occupied; });
    index = thrust::upper_bound(thrust::seq, it, it + ws.cells, ordinal) - it;
  } else {
    auto rank = Target(total.GetMass(), j, ws.slots - 1);
    auto it = dh::MakeTransformIterator<Mass>(
        bins, [] __device__(Cell<weighted> const& c) { return c.GetMass(); });
    index = thrust::upper_bound(thrust::seq, it, it + ws.cells, rank) - it;
  }
  auto cell = bins[index];
  auto lower = index == 0 ? 0 : bins[index - 1].GetMass();
  auto count = cell.count - (index == 0 ? 0 : bins[index - 1].count);
  ws.intervals[col * ws.slots + j] = {
      lower, cell.GetMass(), cell.lo, cell.hi, count, 0, 0, static_cast<unsigned>(index)};
}

// Allocate children proportionally to the number of rows still unresolved. Reserve
// one gap and at least two children per query, so even adversarial samples make progress.
template <bool weighted>
__global__ void Allocate(Workspace<weighted> ws, int max_bin, int* pending) {
  int col = blockIdx.x;
  auto& state = ws.columns[col];
  if (!state.remaining) {
    return;
  }
  auto ranges = ws.intervals + col * ws.slots;
  using Scan = cub::BlockScan<unsigned, kThreads>;
  __shared__ typename Scan::TempStorage temp;
  unsigned sum = 0;
  unsigned largest = 0;
  for (int i = 0; i < ws.slots; i += kThreads) {
    int j = i + threadIdx.x;
    unsigned n = 0;
    if (j < ws.slots && ranges[j].lo != ranges[j].hi &&
        (j == 0 || ranges[j].lo != ranges[j - 1].lo)) {
      n = ranges[j].count;
      largest = max(largest, n);
    }
    unsigned offset, block_sum;
    Scan(temp).ExclusiveSum(n, offset, block_sum);
    __syncthreads();
    if (j < ws.slots) {
      ranges[j].offset = sum + offset;
    }
    sum += block_sum;
  }
  auto step = StepFor(largest);
  auto need_block = __syncthreads_or(step == kFinishBlock);
  auto refine = __syncthreads_or(step == kRefine);
  if (threadIdx.x == 0) {
    auto total = ws.hist[(col + 1) * ws.cells - 1];
    state.keep_all &= total.occupied <= static_cast<unsigned>(max_bin) ||
                      total.count <= static_cast<unsigned>(ws.slots);
    state.total = total.GetMass();
    state.remaining = sum;
    if (sum) {
      // Keep refining possible low-cardinality columns until support is known.
      bool gather = !refine && !state.keep_all && sum <= 2U * ws.cells;
      atomicMax(pending, gather ? (need_block ? kFinishBlock : kFinishWarp) : kRefine);
    }
  }
}

template <bool weighted>
__device__ void Refine(Workspace<weighted> ws, int col, int j) {
  auto total = ws.columns[col].remaining;
  if (!total) {
    return;
  }
  auto ranges = ws.intervals + col * ws.slots;
  auto& a = ranges[j];
  if (j > 0 && a.lo == ranges[j - 1].lo) {
    return;
  }
  auto extra = static_cast<Mass>(ws.cells - 3 * ws.slots);
  auto offset = 3 * j + extra * a.offset / total;
  auto bins = ws.hist + col * ws.cells;
  // Restore the mass of all discarded keys between successive selected intervals.
  // No grid target lies in this gap and it has no support of its own.
  auto gap = a.lower - (j == 0 ? 0 : ranges[j - 1].upper);
  if constexpr (weighted) {
    bins[offset].mass = gap;
  } else {
    bins[offset].count = gap;
  }
  a.offset = offset + 1;
  if (a.lo == a.hi) {
    auto& bin = bins[a.offset];
    bin.lo = a.lo;
    bin.hi = a.hi;
    bin.count = a.count;
    bin.occupied = 1;
    if constexpr (weighted) {
      bin.mass = a.upper - a.lower;
    }
  } else {
    a.width = 2 + extra * a.count / total;
  }
}

struct Pair {
  Key key;
  float weight;
};

struct Destination {
  unsigned cursor;
  bool active;
};

template <bool weighted>
using Candidate = std::conditional_t<weighted, Pair, Key>;

// A short column is one interval covering all queries. After histogram refinement,
// a block covers only the consecutive queries assigned to its gathered interval.
template <int kBlockThreads, bool weighted>
__device__ void SelectBlock(Column state, Key (&keys)[kItems], float (&weights)[kItems], int slots,
                            SketchEntry* out, int max_bin, Interval const* ranges, int first) {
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
  bool exceeds_slots = false;
  for (int i = 0; i < kItems; ++i) {
    if (tails[i]) {
      sorted[offsets[i]] = keys[i];
      prefix[offsets[i]] = sums[i];
      exceeds_slots |= threadIdx.x * kItems + i >= static_cast<unsigned>(slots);
    }
  }
  // Only a complete column can decide to preserve all values locally. Gathered
  // intervals already have their ranks assigned by the column histogram.
  auto fits = !__syncthreads_or(exceeds_slots);
  bool keep_all = !ranges && (fits || distinct <= static_cast<unsigned>(max_bin));
  auto base = ranges ? ranges[first].lower : 0;
  for (int j = first + threadIdx.x; j < slots; j += kBlockThreads) {
    if (ranges && ranges[j].lo != ranges[first].lo) {
      break;
    }
    if (!distinct) {
      out[j] = SketchEntry{0, 0, 0, std::numeric_limits<float>::quiet_NaN()};
      continue;
    }
    unsigned pos = j == 0 ? 0 : distinct - 1;
    if (keep_all) {
      pos = min(static_cast<unsigned>(j), distinct - 1);
    } else if (j != 0 && j != slots - 1) {
      auto total = ranges ? state.total : prefix[distinct - 1];
      auto rank = Target(total, j, slots - 1) - base;
      pos = thrust::upper_bound(thrust::seq, prefix, prefix + distinct, rank) - prefix;
    }
    out[j] = state.Entry(base + (pos == 0 ? 0 : prefix[pos - 1]), base + prefix[pos], sorted[pos]);
  }
}

// Prefix sums in execution order. A CSR column has one candidate per entry
// but needs at most the window's summary budget in output slots.
struct ColumnOffset {
  unsigned rows, slots;
};

struct Output {
  SketchEntry* entries;
  ColumnOffset const* offsets;
  int stride;  // Dense columns have a uniform summary budget.

  __device__ SketchEntry* Data(std::size_t col) const {
    return entries + (offsets ? offsets[col].slots : col * stride);
  }
  __device__ int Size(std::size_t col) const {
    return offsets ? static_cast<int>(offsets[col + 1].slots - offsets[col].slots) : stride;
  }
  Output Slice(std::size_t first) const {
    return offsets ? Output{entries, offsets + first, stride}
                   : Output{entries + first * stride, nullptr, stride};
  }
};

// Whole CSR columns share a packed buffer. Refined intervals reuse the
// histogram with a fixed stride and store their own offsets and counts.
template <bool weighted>
struct Gathered {
  Candidate<weighted>* data;
  ColumnOffset const* offsets;
  std::size_t stride;

  __device__ std::size_t Rows(std::size_t col) const {
    return offsets[col + 1].rows - offsets[col].rows;
  }
  __device__ Candidate<weighted>* Data(std::size_t col) const {
    return data + (offsets ? offsets[col].rows - offsets[0].rows : col * stride);
  }
  __device__ Key Load(std::size_t col, unsigned row, Interval const* range, float* weight) const {
    if (row >= (range ? range->count : Rows(col))) {
      return ~0U;
    }
    auto item = Data(col)[(range ? range->offset : 0) + row];
    if constexpr (weighted) {
      *weight = item.weight;
      return item.key;
    } else {
      return item;
    }
  }
};

// One block per column initially, or per distinct unresolved interval after refinement.
template <int kBlockThreads, bool weighted, typename Input>
__global__ void Finish(Input input, Workspace<weighted> ws, int max_bin, double const* totals,
                       Output out) {
  constexpr bool kGathered = std::is_same_v<Input, Gathered<weighted>>;
  auto col = blockIdx.x;
  int first = 0;
  Interval const* ranges = nullptr;
  if constexpr (kGathered) {
    if (ws.intervals) {
      col = blockIdx.x / ws.slots;
      first = blockIdx.x % ws.slots;
      ranges = ws.intervals + col * ws.slots;
      auto a = ranges[first];
      if (a.lo == a.hi || (first > 0 && ranges[first - 1].lo == a.lo)) {
        return;
      }
    }
  }
  auto state = [&] {
    if constexpr (kGathered) {
      return ranges ? ws.columns[col]
                    : MakeColumn(weighted ? totals[col] : 1.0, input.Rows(col), weighted);
    } else {
      return MakeColumn(weighted ? totals[col] : 1.0, input.rows, weighted);
    }
  }();
  Key keys[kItems];
  float weights[kItems]{};
  for (int i = 0; i < kItems; ++i) {
    auto row = i * kBlockThreads + threadIdx.x;
    if constexpr (kGathered) {
      keys[i] = input.Load(col, row, ranges ? ranges + first : nullptr, &weights[i]);
    } else {
      float value;
      keys[i] =
          row < input.rows && input.Read(row, col, &value, &weights[i]) ? ToOrderedKey(value) : ~0U;
    }
  }
  SelectBlock<kBlockThreads, weighted>(state, keys, weights, out.Size(col), out.Data(col), max_bin,
                                       ranges, first);
}

template <bool weighted, typename Input>
void LaunchFinish(curt::StreamRef stream, NextStep step, std::size_t width, Input input,
                  Workspace<weighted> ws, int max_bin, double const* totals, Output out) {
  auto blocks = static_cast<unsigned>(ws.intervals ? width * ws.slots : width);
  if (step == kFinishWarp) {
    dh::LaunchKernel{blocks, kWarp, 0, stream}(Finish<kWarp, weighted, Input>, input, ws, max_bin,
                                               totals, out);
  } else {
    dh::LaunchKernel{blocks, kThreads, 0, stream}(Finish<kThreads, weighted, Input>, input, ws,
                                                  max_bin, totals, out);
  }
}

template <bool weighted, typename Batch>
void Gather(curt::StreamRef stream, Window<Batch> input, std::size_t first, std::size_t width,
            Workspace<weighted> ws, bool use_directory, Gathered<weighted> candidates,
            unsigned* cursors) {
  Destination* map = nullptr;
  if (ws.intervals) {
    // Allocate checked both the total candidate count and each interval's size.
    static_assert(sizeof(Destination) + 2 * sizeof(Candidate<weighted>) <= sizeof(Cell<weighted>));
    auto cells = width * ws.cells;
    map = reinterpret_cast<Destination*>(candidates.data + 2 * cells);
    dh::safe_cuda(cudaMemsetAsync(map, 0, sizeof(Destination) * cells, stream));
    dh::LaunchN(width * ws.slots, stream, [=] __device__(std::size_t i) {
      auto a = ws.intervals[i];
      if (a.lo != a.hi && (i % ws.slots == 0 || ws.intervals[i - 1].lo != a.lo)) {
        map[(i / ws.slots) * ws.cells + a.cell] = {a.offset, true};
      }
    });
  } else {
    dh::safe_cuda(cudaMemsetAsync(cursors, 0, width * sizeof(unsigned), stream));
  }
  Visit(stream, input, first, width, input.rows,
        [=] __device__(std::size_t col, float value, float weight) {
          auto key = ToOrderedKey(value);
          unsigned* cursor;
          if (map) {
            if (!ws.columns[col].remaining) {
              return;
            }
            auto index = use_directory ? ws.FirstCell(col, key) : ws.SelectedCell(col, key);
            if (index < 0 || !map[col * ws.cells + index].active) {
              return;
            }
            cursor = &map[col * ws.cells + index].cursor;
          } else {
            cursor = &cursors[col];
          }
          // Integer prefix sums make the scatter order of equal keys immaterial.
          auto pos = atomicAdd(cursor, 1U);
          auto& item = candidates.Data(col)[pos];
          if constexpr (weighted) {
            item = {key, weight};
          } else {
            item = key;
          }
        });
}

// Return the tile's finishing step and whether the first-pass directory is
// still the mapping from input values to selected cells.
template <bool weighted, typename Batch>
std::pair<NextStep, bool> RefineTile(Context const* ctx, Window<Batch> input, std::size_t first,
                                     int width, int max_bin, double const* totals,
                                     Workspace<weighted> ws, Output out) {
  auto cuctx = ctx->CUDACtx();
  auto stream = cuctx->Stream();
  auto n_cells = width * ws.cells;
  auto n_slots = width * ws.slots;
  dh::LaunchN(width, stream, [=] __device__(std::size_t col) {
    ws.columns[col] = MakeColumn(weighted ? totals[col] : 1.0, input.rows, weighted);
  });
  auto launch = dh::LaunchKernel{static_cast<unsigned>(width), kThreads, 0, stream};
  if constexpr (std::is_same_v<Batch, Csr>) {
    dh::safe_cuda(cudaMemsetAsync(ws.directory, 0, (width << ws.bits) * sizeof(Prefix), stream));
    Visit(stream, input, first, width, std::min(input.rows, std::size_t{16384}),
          [=] __device__(std::size_t col, float value, float) {
            auto key = ToOrderedKey(value) >> (32 - ws.bits);
            atomicAdd(&ws.directory[(col << ws.bits) + key].width, 1U);
          });
  }
  if (ws.bits == 10) {
    launch(MakeDirectory<10, Batch>, input, first, ws.cells, ws.directory);
  } else {
    launch(MakeDirectory<8, Batch>, input, first, ws.cells, ws.directory);
  }
  dh::CachingDeviceUVector<int> pending(1);
  auto keys =
      dh::MakeIndexTransformIter([=] XGBOOST_DEVICE(std::size_t i) { return i / ws.cells; });
  // The directory resolves the high bits on the first pass. Every
  // refinement halves the observed key span or shrinks it further.
  int round = 0, step;
  for (;; ++round) {
    CHECK_LE(round, 32 - ws.bits);
    bool initial = round == 0;
    dh::LaunchN(n_cells, stream, [=] __device__(std::size_t i) {
      ws.hist[i] = {};
      ws.hist[i].lo = ~0U;
    });
    if (!initial) {
      dh::LaunchN(n_slots, stream,
                  [=] __device__(std::size_t i) { Refine(ws, i / ws.slots, i % ws.slots); });
    }
    Visit(stream, input, first, width, input.rows,
          [=] __device__(std::size_t col, float value, float weight) {
            if (!ws.columns[col].remaining) {
              return;
            }
            auto key = ToOrderedKey(value);
            auto cell = ws.Lookup(col, key, initial);
            if (!cell) {
              return;
            }
            atomicMin(&cell->lo, key);
            atomicMax(&cell->hi, key);
            if constexpr (weighted) {
              atomicAdd(&cell->mass, ws.columns[col].Encode(weight));
            }
            if (atomicAdd(&cell->count, 1U) == 0) {
              cell->occupied = 1;
            }
          });
    thrust::inclusive_scan_by_key(cuctx->CTP(), keys, keys + n_cells, ws.hist, ws.hist,
                                  cuda::std::equal_to<std::size_t>{}, Accumulate{});
    dh::LaunchN(n_slots, stream, [=] __device__(std::size_t i) {
      Select(ws, i / ws.slots, i % ws.slots, initial, max_bin);
    });
    dh::safe_cuda(cudaMemsetAsync(pending.data(), 0, sizeof(int), stream));
    dh::LaunchKernel{static_cast<unsigned>(width), kThreads, 0, stream}(Allocate<weighted>, ws,
                                                                        max_bin, pending.data());
    dh::safe_cuda(
        cudaMemcpyAsync(&step, pending.data(), sizeof(int), cudaMemcpyDeviceToHost, stream));
    stream.Sync();
    if (step != kRefine) {
      break;
    }
  }
  dh::LaunchN(n_slots, stream, [=] __device__(std::size_t i) {
    auto a = ws.intervals[i];
    auto col = i / ws.slots;
    auto j = static_cast<int>(i % ws.slots);
    // Columns shorter than the shared rank grid resolve all keys as
    // singletons. Omit their trailing copies of the last key.
    if (a.lo == a.hi && j < out.Size(col)) {
      out.Data(col)[j] = a.count ? ws.columns[col].Entry(a.lower, a.upper, a.lo)
                                 : SketchEntry{0, 0, 0, std::numeric_limits<float>::quiet_NaN()};
    }
  });
  return {static_cast<NextStep>(step), round == 0};
}

// Compact each feature independently in its own slots before packing the window.
// An all-missing column contains only NaN padding and contributes no entries.
__global__ void Compact(Output output, Span<bst_feature_t const> features, bst_idx_t* sizes) {
  auto col = blockIdx.x;
  auto data = output.Data(col);
  auto slots = output.Size(col);
  using Scan = cub::BlockScan<unsigned, kThreads>;
  __shared__ typename Scan::TempStorage temp;
  unsigned count = 0;
  for (int i = 0; i < slots; i += kThreads) {
    int j = i + threadIdx.x;
    auto e = j < slots ? data[j] : SketchEntry{};
    unsigned keep = j < slots && !CheckNAN(e.value) && (j == 0 || e.value != data[j - 1].value);
    unsigned offset, n;
    Scan(temp).ExclusiveSum(keep, offset, n);
    __syncthreads();
    if (keep) {
      data[count + offset] = e;
    }
    count += n;
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    sizes[features.empty() ? col : features[col]] = count;
  }
}

// The expected number of gathered pairs is roughly rows * slots / cells. Size for
// two pairs per cell with extra space for sampling variation. Reserve at least
// three cells per rank for refinement.
struct Layout {
  std::size_t slots, cells;
  int bits;

  Layout(std::size_t rows, std::size_t budget) : slots{std::min(budget, rows)} {
    auto target = static_cast<std::size_t>(std::ceil(1.25 * std::sqrt(rows * (slots - 1) / 2.0)));
    cells = std::max({std::size_t{256}, 3 * slots, std::min(12 * (slots - 1), target)});
    bits = cells >= 2048 ? 10 : 8;
  }
  template <bool weighted>
  std::size_t Bytes() const {
    return cells * sizeof(Cell<weighted>) + slots * sizeof(Interval) +
           (1 << bits) * sizeof(Prefix) + sizeof(Column);
  }
};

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
               bst_bin_t max_bin, Layout layout, Span<ColumnOffset const> offsets, Output output) {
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
  // The initial interval is implicit. Dense columns can finish directly,
  // while CSR needs only the candidates and one cursor per column.
  constexpr bool kSparse = std::is_same_v<Batch, Csr>;
  auto start = StepFor(capacity);
  bool refine = start == kRefine;
  // A large max_bin can push one column over the tile budget. Always allow one.
  auto width =
      refine ? std::clamp(kWorkspace / layout.Bytes<weighted>(), std::size_t{1}, cols) : cols;
  auto n_refine = refine ? width : 0;
  std::size_t n_candidates = 0;
  unsigned* cursors = nullptr;
  if constexpr (kSparse) {
    if (!refine) {
      auto nnz = offsets.back().rows - offsets.front().rows;
      n_candidates = std::min<std::size_t>(nnz, kWorkspace / sizeof(Candidate<weighted>));
      cursors = input.batch.cursors;
    }
  }
  dh::CachingDeviceUVector<Column> states(n_refine);
  dh::CachingDeviceUVector<Prefix> directory(n_refine << layout.bits);
  dh::CachingDeviceUVector<Cell<weighted>> hist(n_refine * layout.cells);
  dh::CachingDeviceUVector<Interval> intervals(n_refine * layout.slots);
  dh::CachingDeviceUVector<Candidate<weighted>> buffer(n_candidates);
  Workspace<weighted> ws{static_cast<int>(layout.slots),
                         static_cast<int>(layout.cells),
                         layout.bits,
                         states.data(),
                         directory.data(),
                         hist.data(),
                         intervals.data()};
  for (std::size_t first = 0, end = 0; first < cols; first = end) {
    end = std::min(first + width, cols);
    if (n_candidates && offsets[end].rows - offsets[first].rows > n_candidates) {
      auto limit = offsets[first].rows + n_candidates;
      auto last = std::upper_bound(offsets.begin() + first, offsets.end(), limit,
                                   [](std::size_t n, ColumnOffset ptr) { return n < ptr.rows; });
      end = last - offsets.begin() - 1;
    }
    auto n = end - first;
    auto tile_totals = weighted ? totals.data() + first : nullptr;
    auto out = output.Slice(first);
    auto [step, use_directory] =
        refine ? RefineTile(ctx, input, first, n, max_bin, tile_totals, ws, out)
               : std::pair{start, false};
    if (step == kDone) {
      continue;
    }
    if constexpr (!kSparse) {
      if (!refine) {
        LaunchFinish(stream, step, n, input, ws, max_bin, tile_totals, out);
        continue;
      }
    }
    Gathered<weighted> candidates{
        refine ? reinterpret_cast<Candidate<weighted>*>(ws.hist) : buffer.data(),
        refine ? nullptr : out.offsets, 2 * layout.cells};
    Gather(stream, input, first, n, ws, use_directory, candidates, cursors);
    LaunchFinish(stream, step, n, candidates, ws, max_bin, tile_totals, out);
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
    Visit(stream, input_, tile.begin(), tile.Size(), input_.rows,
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
    Visit(stream, input_, 0, cols, input_.rows,
          [=] __device__(std::size_t col, float value, float) {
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
      dh::LaunchKernel{static_cast<unsigned>(tile.Size()), kThreads, 0, stream}(
          WriteCategories, input_.features.subspan(tile.begin(), tile.Size()),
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
  std::vector<bst_feature_t> numerical, categorical, index;
  std::vector<ColumnOffset> offsets;
  constexpr bool kSparse = std::is_same_v<Batch, Csr>;
  // Each class retains feature order for the sorted CSR row searches.
  struct Columns {
    std::size_t width{0}, max_rows{0};
  };
  std::array<Columns, kRefine + 1> classes{};
  if constexpr (kSparse) {
    index.resize(input.cols);
    offsets.push_back({});
    for (auto step : {kFinishWarp, kFinishBlock, kRefine}) {
      auto& columns = classes[step];
      for (bst_feature_t col = 0; col < input.cols; ++col) {
        auto n = counts[col];
        if (!n || StepFor(n) != step || IsCat(types, col)) {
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
    classes[StepFor(input.rows)] = {cols, input.rows};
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
    Output output{entries.data(), kSparse ? d_offsets.data().get() : nullptr,
                  static_cast<int>(budget)};
    auto ids = dh::ToSpan(num_ids);
    std::size_t first = 0;
    for (auto [n, max_rows] : classes) {
      if (!n) {
        continue;
      }
      input.features = ids.empty() ? Span<bst_feature_t const>{} : ids.subspan(first, n);
      auto layout = Layout{max_rows, budget};
      auto rows = kSparse ? Span<ColumnOffset const>{offsets}.subspan(first, n + 1)
                          : Span<ColumnOffset const>{};
      auto out = output.Slice(first);
      if (input.weights.empty()) {
        Numerical<false>(ctx, input, n, max_rows, max_bin, layout, rows, out);
      } else {
        Numerical<true>(ctx, input, n, max_rows, max_bin, layout, rows, out);
      }
      first += n;
    }
    auto launch = dh::LaunchKernel{static_cast<unsigned>(cols), kThreads, 0, stream};
    launch(Compact, output, ids, ptr.data());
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
  Visit(stream, input, 0, cols, input.rows, [=] __device__(std::size_t col, float, float w) {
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
  Visit(stream, input, 0, cols, input.rows, [=] __device__(std::size_t col, float, float w) {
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
