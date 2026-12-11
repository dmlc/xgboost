/**
 * Copyright 2017-2025, XGBoost contributors
 */
#pragma once
#include <algorithm>                                 // for max, min, sort
#include <array>                                     // for array
#include <cstddef>                                   // for size_t
#include <cstdint>                                   // for int32_t, uint32_t
#include <cub/agent/single_pass_scan_operators.cuh>  // for ScanTileState, TilePrefixCallbackOp
#include <cub/block/block_load.cuh>                  // for LoadDirectWarpStriped
#include <cub/warp/warp_scan.cuh>                    // for WarpScan
#include <cuda/std/functional>                       // for plus
#include <vector>                                    // for vector

#include "../../common/cuda_compat.cuh"     // for CUDA compatibility
#include "../../common/cuda_context.cuh"    // for CUDAContext
#include "../../common/device_helpers.cuh"  // for MakeTransformIterator
#include "expand_entry.cuh"                 // for GPUExpandEntry
#include "xgboost/base.h"                   // for bst_idx_t
#include "xgboost/context.h"                // for Context
#include "xgboost/span.h"                   // for Span

namespace xgboost::tree {
namespace cuda_impl {
using RowIndexT = std::uint32_t;
// The rows of a node are split into tiles of this size, a block partitions one tile.
inline constexpr std::int32_t kPartitionTileRows = 1024;
inline constexpr std::int32_t kPartitionBlockThreads = 256;
inline constexpr std::int32_t kPartitionTileWords = kPartitionTileRows / 32;
// Each warp handles this many words of 32 rows.
inline constexpr std::int32_t kPartitionWarpWords =
    kPartitionTileWords / (kPartitionBlockThreads / 32);
}  // namespace cuda_impl

/**
 * @brief The two row buffers of a partitioner.
 *
 * Partitioning a node moves its rows from its buffer to the other one, so the rows of a node at
 * depth d are in buffer d % 2. A node's segment is the same range in both buffers.
 */
template <typename T>
struct RowBuffers {
  common::Span<T> buffers[2];

  [[nodiscard]] XGBOOST_DEVICE common::Span<T> operator[](std::int32_t i) const {
    // A select instead of indexing, so the array is not placed in local memory.
    return i == 0 ? buffers[0] : buffers[1];
  }
};

/**
 * @brief Used to demarcate a contiguous set of row indices associated with some tree
 *        node.
 */
struct Segment {
  cuda_impl::RowIndexT begin{0};
  cuda_impl::RowIndexT end{0};

  Segment() = default;

  Segment(cuda_impl::RowIndexT begin, cuda_impl::RowIndexT end) : begin(begin), end(end) {
    CHECK_GE(end, begin);
  }
  [[nodiscard]] XGBOOST_DEVICE bst_idx_t Size() const { return end - begin; }
};

template <typename OpDataT>
struct PerNodeData {
  Segment segment;
  OpDataT data;
  /** @brief The number of tiles before this node in the node batch. */
  cuda_impl::RowIndexT tile_offset{0};
  /** @brief The buffer holding the rows of this node, see @ref RowBuffers. */
  std::int32_t buffer{0};
};

/**
 * @brief Status of each tile for the decoupled look-back, holding the number of rows going left.
 *
 * The prefix of a node starts at its first tile, which publishes its count as inclusive, so the
 * look-back of a tile never goes past the first tile of its node.
 */
using PartitionTileState = cub::ScanTileState<std::uint32_t>;

template <typename TileStateT>
__global__ void InitPartitionTileStateKernel(TileStateT tile_state, std::int32_t n_tiles) {
  tile_state.InitializeStatus(n_tiles);
}

/** @brief The state of one launch of the partition kernel. */
struct PartitionLaunchState {
  PartitionTileState tiles;
  // The number of tiles taken by the blocks, see @ref PartitionKernel.
  std::uint32_t* n_taken;
};

/**
 * @brief Two launch states for the partition kernel, which must be reset before a launch.
 *
 * A launch uses one of them, and resets the other one for the next launch: its counter, and the
 * tiles the previous launch used.
 */
struct PartitionTileStates {
  // The counter is followed by the tile status, in each state.
  static constexpr std::size_t kCounterBytes = 16;

  dh::DeviceUVector<std::uint8_t> storage;
  // The number of tiles and bytes of the tile status of each state.
  std::size_t capacity{0};
  std::size_t tile_bytes{0};
  // The state used by the next launch.
  std::int32_t current{0};
  // The number of tiles used in the other state by the previous launch.
  std::size_t n_dirty{0};

  [[nodiscard]] PartitionLaunchState Get(std::int32_t i) {
    auto* ptr = storage.data() + i * (kCounterBytes + tile_bytes);
    PartitionLaunchState state{{}, reinterpret_cast<std::uint32_t*>(ptr)};
    dh::safe_cuda(state.tiles.Init(static_cast<int>(capacity), ptr + kCounterBytes, tile_bytes));
    return state;
  }
};

namespace cuda_impl {
using PartitionWarpScanT = cub::WarpScan<std::uint32_t>;
using PartitionTilePrefixT =
    cub::TilePrefixCallbackOp<std::uint32_t, cuda::std::plus<>, PartitionTileState>;

/**
 * @brief Rank the rows going left within a tile.
 *
 * Word j of a warp holds the rows (warp * kPartitionWarpWords + j) * 32 + lane. Each warp ballots
 * its words, and warp 0 scans the number of left rows of each word. Called by all threads.
 *
 * @param go_left     The decision for each row of this thread.
 * @param bits        Output, the ballot of each word of this warp.
 * @param word_offset Output in shared memory, the number of left rows in the tile before each word.
 *                    Visible to all threads after the next barrier.
 *
 * @return The number of left rows in the tile, valid in warp 0.
 */
XGBOOST_DEV_INLINE std::uint32_t RankLeft(bool const (&go_left)[kPartitionWarpWords],
                                          std::uint32_t (&bits)[kPartitionWarpWords],
                                          std::uint32_t* word_offset,
                                          PartitionWarpScanT::TempStorage& storage) {
  auto const warp = threadIdx.x / 32, lane = threadIdx.x % 32;
#pragma unroll
  for (std::int32_t j = 0; j < kPartitionWarpWords; ++j) {
    bits[j] = __ballot_sync(0xffffffff, go_left[j]);
    if (lane == 0) {
      word_offset[warp * kPartitionWarpWords + j] = __popc(bits[j]);
    }
  }
  __syncthreads();
  std::uint32_t n_left = 0;
  if (warp == 0) {
    PartitionWarpScanT{storage}.ExclusiveSum(word_offset[lane], word_offset[lane], n_left);
  }
  return n_left;
}

/**
 * @brief The number of left rows in the tile before the row of this lane in a word.
 *
 * @param word_offset See @ref RankLeft.
 * @param bits        The ballot of the word.
 * @param word        The index of the word in the tile.
 */
XGBOOST_DEV_INLINE std::uint32_t NLeftBefore(std::uint32_t const* word_offset, std::uint32_t bits,
                                             std::int32_t word) {
  auto const lanemask_lt = (1u << (threadIdx.x % 32)) - 1u;
  return word_offset[word] + __popc(bits & lanemask_lt);
}

/**
 * @brief The number of left rows in the tiles before tile t in its node.
 *
 * The first tile of a node publishes its count as inclusive without looking back. Every other tile
 * publishes its count, then looks back at the tiles before it until it finds an inclusive count,
 * which it reaches at the latest at the first tile of the node. The tiles before t were taken by
 * blocks that have started, so the look-back doesn't wait for a block that can't run. Called by
 * warp 0.
 *
 * @param first_tile The first tile of the node.
 * @param n_left     The number of left rows in tile t.
 *
 * @return The number of left rows before the tile, valid in lane 0.
 */
XGBOOST_DEV_INLINE std::uint32_t NLeftBeforeTile(PartitionTileState tile_state,
                                                 PartitionTilePrefixT::TempStorage& storage,
                                                 std::uint32_t t, std::uint32_t first_tile,
                                                 std::uint32_t n_left) {
  if (t == first_tile) {
    if (threadIdx.x == 0) {
      tile_state.SetInclusive(t, n_left);
    }
    return 0;
  }
  PartitionTilePrefixT prefix{tile_state, storage, cuda::std::plus<>{}, static_cast<int>(t)};
  return prefix(n_left);
}
}  // namespace cuda_impl

/**
 * @brief Partition the rows of a batch of nodes in a single pass.
 *
 * Each block reads a tile of a node's rows from the node's buffer, and writes them to the other
 * buffer: left rows from the beginning of the segment, right rows from the end. The offset of a
 * tile is the number of rows going left in the tiles before it in the same node, found with a
 * decoupled look-back, so the order of the rows is stable for the left rows and reversed for the
 * right rows.
 *
 * Blocks take tiles from a counter in the order they start, instead of using the block index.
 *
 * @param next_state The state of the next launch, where the counter and the first n_reset tiles
 *                   are reset.
 */
template <typename OpT, typename OpDataT>
__global__ __launch_bounds__(cuda_impl::kPartitionBlockThreads) void PartitionKernel(
    dh::LDGIterator<PerNodeData<OpDataT>> batch_info, std::int32_t n_nodes, std::uint32_t n_tiles,
    RowBuffers<cuda_impl::RowIndexT> ridx, PartitionLaunchState state,
    PartitionLaunchState next_state, std::int32_t n_reset, cuda_impl::RowIndexT* d_counts, OpT op) {
  // Reset the state of the next launch, see @ref PartitionTileStates.
  next_state.tiles.InitializeStatus(n_reset);
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    *next_state.n_taken = 0;
  }

  using cuda_impl::kPartitionTileRows;
  using cuda_impl::kPartitionTileWords;
  using cuda_impl::kPartitionWarpWords;
  using RowIndexT = cuda_impl::RowIndexT;
  __shared__ union {
    typename cuda_impl::PartitionWarpScanT::TempStorage scan;
    typename cuda_impl::PartitionTilePrefixT::TempStorage prefix;
  } temp_storage;
  __shared__ std::uint32_t word_offset[kPartitionTileWords];
  // Where this tile starts writing its left rows and its right rows in the node.
  __shared__ std::uint32_t base[2];
  __shared__ std::uint32_t tile_idx;

  auto const warp = threadIdx.x / 32, lane = threadIdx.x % 32;

  // Empty nodes have no tiles, write their counts here.
  if (blockIdx.x == 0) {
    for (std::int32_t i = threadIdx.x; i < n_nodes; i += blockDim.x) {
      if (batch_info[i].segment.Size() == 0) {
        d_counts[i] = 0;
      }
    }
  }

  // Take the next tile.
  if (threadIdx.x == 0) {
    tile_idx = atomicAdd(state.n_taken, 1u);
  }
  __syncthreads();
  std::uint32_t const t = tile_idx;
  if (t >= n_tiles) {
    return;
  }
  // Find the node of this tile, empty nodes are skipped.
  auto offsets = dh::MakeTransformIterator<RowIndexT>(
      dh::make_counting_iterator(0), [=](std::int32_t i) { return batch_info[i].tile_offset; });
  auto i = static_cast<std::int32_t>(dh::SegmentId(offsets, offsets + n_nodes, t));
  auto const node = batch_info[i];
  auto const& segment = node.segment;
  RowIndexT const* in = ridx[node.buffer].data();
  RowIndexT* out = ridx[1 - node.buffer].data();
  auto tile = segment.begin + (t - node.tile_offset) * kPartitionTileRows;
  auto n_rows = std::min(segment.end - tile, static_cast<RowIndexT>(kPartitionTileRows));

  // Load the tile, word j of a warp holds the rows (warp * kPartitionWarpWords + j) * 32 + lane.
  RowIndexT rows[kPartitionWarpWords];
  cub::LoadDirectWarpStriped(threadIdx.x, in + tile, rows, n_rows, RowIndexT{0});
  // Evaluate the split for each row, rows past the end of the tile don't go left.
  bool go_left[kPartitionWarpWords];
#pragma unroll
  for (std::int32_t j = 0; j < kPartitionWarpWords; ++j) {
    auto local = (warp * kPartitionWarpWords + j) * 32 + lane;
    go_left[j] = local < n_rows && op(rows[j], node.data);
  }

  std::uint32_t bits[kPartitionWarpWords];
  auto n_left = cuda_impl::RankLeft(go_left, bits, word_offset, temp_storage.scan);
  if (warp == 0) {
    __syncwarp();  // The scan storage is reused by the look-back.
    auto n_left_before =
        cuda_impl::NLeftBeforeTile(state.tiles, temp_storage.prefix, t, node.tile_offset, n_left);
    if (lane == 0) {
      // The rows before this tile in the node are split into n_left_before on the left, and the
      // rest on the right.
      base[0] = n_left_before;
      base[1] = tile - segment.begin - n_left_before;
      // The last tile of the node has the left count of the node.
      if (tile + n_rows == segment.end) {
        d_counts[i] = n_left_before + n_left;
      }
    }
  }
  __syncthreads();

  // Write the left rows in order from the beginning of the segment, and the right rows in reverse
  // order from the end.
#pragma unroll
  for (std::int32_t j = 0; j < kPartitionWarpWords; ++j) {
    auto local = (warp * kPartitionWarpWords + j) * 32 + lane;
    if (local < n_rows) {
      auto n_left_before = cuda_impl::NLeftBefore(word_offset, bits[j], warp * kPartitionWarpWords + j);
      if (go_left[j]) {
        out[segment.begin + base[0] + n_left_before] = rows[j];
      } else {
        // local - n_left_before is the number of right rows before this row in the tile.
        out[segment.end - 1 - (base[1] + local - n_left_before)] = rows[j];
      }
    }
  }
}

/**
 * @brief Partition the rows of a batch of nodes, from the buffer of each node to the other one.
 *
 * @param d_batch_info Node data, with the size of the input number of nodes.
 * @param n_tiles      The number of tiles, see @ref PerNodeData::tile_offset.
 * @param d_counts     Output, the number of rows going left for each node.
 * @param p_states     The tile states, kept between launches.
 */
template <typename OpT, typename OpDataT>
void SortPositionBatch(Context const* ctx, common::Span<const PerNodeData<OpDataT>> d_batch_info,
                       RowBuffers<cuda_impl::RowIndexT> ridx,
                       common::Span<cuda_impl::RowIndexT> d_counts, std::size_t n_tiles, OpT op,
                       PartitionTileStates* p_states) {
  auto stream = ctx->CUDACtx()->Stream();
  auto n_nodes = d_batch_info.size();
  auto& states = *p_states;
  auto init = [&](PartitionTileState tiles, std::size_t n) {
    auto n_init_blocks = std::max<std::size_t>(common::DivRoundUp(n, 256), 1);
    dh::LaunchKernel{static_cast<std::uint32_t>(n_init_blocks), 256, 0, stream}(
        InitPartitionTileStateKernel<PartitionTileState>, tiles, static_cast<std::int32_t>(n));
  };
  // Allocated even without tiles, the kernel resets the next state.
  if (n_tiles > states.capacity || states.storage.empty()) {
    states.capacity = n_tiles;
    dh::safe_cuda(PartitionTileState::AllocationSize(static_cast<int>(n_tiles), states.tile_bytes));
    states.tile_bytes = common::DivRoundUp(states.tile_bytes, 16) * 16;
    states.storage.resize(2 * (PartitionTileStates::kCounterBytes + states.tile_bytes));
    dh::safe_cuda(cudaMemsetAsync(states.storage.data(), 0, states.storage.size(), stream));
    init(states.Get(0).tiles, states.capacity);
    init(states.Get(1).tiles, states.capacity);
    states.n_dirty = 0;
  }
  // At least one block, to write the counts of empty nodes.
  auto n_blocks = static_cast<std::uint32_t>(std::max<std::size_t>(n_tiles, 1));
  auto next_state = states.Get(1 - states.current);
  auto n_reset = states.n_dirty;
  if (n_reset > static_cast<std::size_t>(n_blocks) * cuda_impl::kPartitionBlockThreads) {
    init(next_state.tiles, n_reset);
    n_reset = 0;
  }
  dh::LaunchKernel{n_blocks, cuda_impl::kPartitionBlockThreads, 0, stream}(
      PartitionKernel<OpT, OpDataT>, dh::LDGIterator<PerNodeData<OpDataT>>{d_batch_info.data()},
      static_cast<std::int32_t>(n_nodes), static_cast<std::uint32_t>(n_tiles), ridx,
      states.Get(states.current), next_state, static_cast<std::int32_t>(n_reset), d_counts.data(),
      op);
  states.n_dirty = n_tiles;
  states.current = 1 - states.current;
}

struct NodePositionInfo {
  Segment segment;
  bst_node_t left_child = -1;
  bst_node_t right_child = -1;
  // The buffer holding the rows of this node, see @ref RowBuffers.
  std::int32_t buffer = -1;
  [[nodiscard]] XGBOOST_DEVICE bool IsLeaf() const { return buffer >= 0 && left_child == -1; }
};

struct LeafInfo {
  bst_node_t work_id;
  NodePositionInfo node;
};

/** @brief Start of the rows of a leaf, and the buffer holding them. */
struct LeafStart {
  cuda_impl::RowIndexT begin;
  bst_node_t node_id;
  std::int32_t buffer;
  std::int32_t committed_buffer;
};

/** \brief Class responsible for tracking subsets of rows as we add splits and
 * partition training rows into different leaf nodes. */
class RowPartitioner {
 public:
  using RowIndexT = cuda_impl::RowIndexT;

 private:
  /**
   * In here if you want to find the rows belong to a node nid, first you need to get the
   * indices segment from ridx_segments[nid], then get the row index that represents
   * position of row in input data X.  `RowPartitioner::GetRows` would be a good starting
   * place to get a sense what are these vector storing.
   *
   * node id -> segment -> indices of rows belonging to node
   */

  /** @brief Range of row index for each node, pointers into ridx below. */
  std::vector<NodePositionInfo> ridx_segments_;
  /**
   * @brief mapping for node id -> rows.
   *
   * This looks like:
   * node id  |    1    |    2   |
   * rows idx | 3, 5, 1 | 13, 31 |
   */
  std::array<dh::DeviceUVector<RowIndexT>, 2> ridx_;
  // Storage for the @ref PartitionState of the partition kernel.
  PartitionTileStates partition_state_;

  [[nodiscard]] RowBuffers<RowIndexT> Buffers() {
    return {{dh::ToSpan(ridx_[0]), dh::ToSpan(ridx_[1])}};
  }
  dh::PinnedMemory pinned_;
  dh::PinnedMemory pinned2_;
  bst_node_t n_nodes_{0};  // Counter for internal checks.

 public:
  /**
   * @param ctx Context for device ordinal and stream.
   * @param n_samples The number of samples in each batch.
   * @param base_rowid The base row index for the current batch.
   */
  RowPartitioner() = default;
  void Reset(Context const* ctx, bst_idx_t n_samples, bst_idx_t base_rowid);

  ~RowPartitioner();
  RowPartitioner(const RowPartitioner&) = delete;
  RowPartitioner& operator=(const RowPartitioner&) = delete;

  /**
   * \brief Gets the row indices of training instances in a given node.
   */
  common::Span<const RowIndexT> GetRows(bst_node_t nidx);

  /**
   * @brief Gets both row buffers, see @ref RowBuffers.
   */
  [[nodiscard]] RowBuffers<const RowIndexT> GetBuffers() const {
    return {{dh::ToSpan(ridx_[0]), dh::ToSpan(ridx_[1])}};
  }
  /**
   * @brief Get the number of rows in this partitioner.
   */
  std::size_t Size() const { return ridx_[0].size(); }

  [[nodiscard]] bool IsPartitioned(bst_node_t work_id) const {
    return ridx_segments_.at(work_id).left_child >= 0;
  }

  [[nodiscard]] bst_node_t GetNumNodes() const { return n_nodes_; }

  /**
   * @brief Convenience method for testing.
   */
  std::vector<RowIndexT> GetRowsHost(bst_node_t nidx);

  [[nodiscard]] std::vector<LeafInfo> GetLeaves(
      common::Span<bst_node_t const> work_to_node = {}) const {
    std::vector<LeafInfo> leaves;
    bst_node_t work_id = 0;
    for (auto const& node : this->ridx_segments_) {
      // The first unmapped children mark a committed model leaf, even when its rows
      // now occupy several descendant segments in different buffers.
      auto mapped = [&](bst_node_t id) {
        return static_cast<std::size_t>(id) < work_to_node.size() && work_to_node[id] >= 0;
      };
      if (node.buffer >= 0 && (work_to_node.empty() || mapped(work_id)) &&
          (node.IsLeaf() || (!work_to_node.empty() && !mapped(node.left_child)))) {
        leaves.push_back({work_id, node});
      }
      work_id += 1;
    }
    return leaves;
  }

  /**
   * \brief Updates the tree position for set of training instances being split
   * into left and right child nodes. Accepts a user-defined lambda specifying
   * which branch each training instance should go down.
   *
   * \param splits Entries identifying the parents and how to route their rows.
   * \param op Device predicate returning whether a row goes to the left child.
   */
  template <typename UpdatePositionOpT>
  void UpdatePositionBatch(Context const* ctx, common::Span<GPUExpandEntry const> splits,
                           UpdatePositionOpT op) {
    if (splits.empty()) {
      return;
    }
    this->n_nodes_ += 2 * splits.size();
    auto h_batch_info = pinned2_.GetSpan<PerNodeData<GPUExpandEntry>>(splits.size());
    dh::TemporaryArray<PerNodeData<GPUExpandEntry>> d_batch_info(splits.size());
    std::size_t n_tiles = 0;
    for (std::size_t i = 0; i < splits.size(); ++i) {
      auto const& node = ridx_segments_.at(splits[i].work_id);
      h_batch_info[i] = {node.segment, splits[i], static_cast<RowIndexT>(n_tiles), node.buffer};
      n_tiles += common::DivRoundUp(node.segment.Size(), cuda_impl::kPartitionTileRows);
    }
    dh::safe_cuda(cudaMemcpyAsync(d_batch_info.data().get(), h_batch_info.data(),
                                  h_batch_info.size_bytes(), cudaMemcpyDefault,
                                  ctx->CUDACtx()->Stream()));
    // Temporary arrays
    auto h_counts = pinned_.GetSpan<RowIndexT>(splits.size());
    // Written for every node by the kernel.
    dh::TemporaryArray<RowIndexT> d_counts(splits.size());

    // Partition the rows of all nodes according to the operator
    SortPositionBatch<UpdatePositionOpT, GPUExpandEntry>(ctx, dh::ToSpan(d_batch_info),
                                                         this->Buffers(), dh::ToSpan(d_counts),
                                                         n_tiles, op, &this->partition_state_);

    dh::safe_cuda(cudaMemcpyAsync(h_counts.data(), d_counts.data().get(), h_counts.size_bytes(),
                                  cudaMemcpyDefault, ctx->CUDACtx()->Stream()));
    // TODO(Rory): this synchronisation hurts performance a lot
    // Future optimisation should find a way to skip this
    ctx->CUDACtx()->Stream().Sync();

    // Update segments
    for (std::size_t i = 0; i < splits.size(); i++) {
      auto const& split = splits[i];
      auto left = split.left_work_id;
      auto right = split.RightWorkId();
      auto segment = ridx_segments_.at(split.work_id).segment;
      auto buffer = ridx_segments_.at(split.work_id).buffer;
      auto left_count = h_counts[i];
      CHECK_LE(left_count, segment.Size());
      ridx_segments_.resize(std::max(static_cast<bst_node_t>(ridx_segments_.size()), right + 1));
      ridx_segments_[split.work_id] = NodePositionInfo{segment, left, right, buffer};
      // The children are in the other buffer.
      ridx_segments_[left] =
          NodePositionInfo{Segment{segment.begin, segment.begin + left_count}, -1, -1, 1 - buffer};
      ridx_segments_[right] =
          NodePositionInfo{Segment{segment.begin + left_count, segment.end}, -1, -1, 1 - buffer};
    }
  }

  /**
   * @brief Finalise the position of all training instances after tree construction is
   * complete. Does not update any other meta information in this data structure, so
   * should only be used at the end of training.
   *
   * @param p_out_position Node index for each row in this batch.
   * @param op Device lambda. Receives the global row index and current position, and returns the
   *           new position for this training instance.
   */
  template <typename FinalisePositionOpT>
  void FinalisePosition(Context const* ctx, common::Span<bst_node_t> d_out_position,
                        bst_idx_t base_ridx, FinalisePositionOpT op,
                        common::Span<bst_node_t const> work_to_node = {}) {
    CHECK_GE(d_out_position.size(), this->Size());
    // The leaves with rows, ordered by their segments, which cover all rows.
    std::vector<LeafStart> h_leaves;
    std::vector<bst_node_t> descendants;
    for (auto const& [work_id, node] : this->GetLeaves(work_to_node)) {
      auto node_id = work_to_node.empty() ? work_id : work_to_node[work_id];
      descendants.push_back(work_id);
      while (!descendants.empty()) {
        auto const& part = ridx_segments_.at(descendants.back());
        descendants.pop_back();
        if (part.IsLeaf()) {
          if (part.segment.Size() != 0) {
            h_leaves.push_back({part.segment.begin, node_id, part.buffer, node.buffer});
          }
        } else {
          descendants.push_back(part.left_child);
          descendants.push_back(part.right_child);
        }
      }
    }
    if (h_leaves.empty()) {
      return;
    }
    std::sort(h_leaves.begin(), h_leaves.end(),
              [](LeafStart const& l, LeafStart const& r) { return l.begin < r.begin; });
    dh::TemporaryArray<LeafStart> d_leaves_storage(h_leaves.size());
    dh::safe_cuda(cudaMemcpyAsync(d_leaves_storage.data().get(), h_leaves.data(),
                                  sizeof(LeafStart) * h_leaves.size(), cudaMemcpyDefault,
                                  ctx->CUDACtx()->Stream()));

    // Scatter the leaf of each row into the output, searching the leaf of each row.
    auto d_leaves = dh::ToSpan(d_leaves_storage);
    auto ridx = this->Buffers();
    dh::LaunchN<1>(this->Size(), ctx->CUDACtx()->Stream(), [=] __device__(std::size_t i) {
      auto begin = dh::MakeTransformIterator<cuda_impl::RowIndexT>(
          d_leaves.data(), [] XGBOOST_DEVICE(LeafStart const& leaf) { return leaf.begin; });
      auto leaf = d_leaves[dh::SegmentId(begin, begin + d_leaves.size(), i)];
      auto row = ridx[leaf.buffer][i];
      // Reassemble the committed leaf in one buffer for the vector-leaf gradient reduction.
      if (leaf.committed_buffer != leaf.buffer) {
        ridx[leaf.committed_buffer][i] = row;
      }
      d_out_position[row - base_ridx] = leaf.node_id;
    });
    // Then finalise the positions in row order, so the reads by `op` are contiguous.
    dh::LaunchN<1>(this->Size(), ctx->CUDACtx()->Stream(), [=] __device__(std::size_t i) {
      d_out_position[i] = op(i + base_ridx, d_out_position[i]);
    });
  }
};

// Partitioner for all batches, used for external memory training.
class RowPartitionerBatches {
 private:
  // Partitioners for each batch.
  std::vector<std::unique_ptr<RowPartitioner>> partitioners_;

 public:
  void Reset(Context const* ctx, std::vector<bst_idx_t> const& batch_ptr) {
    CHECK_GE(batch_ptr.size(), 2);
    std::size_t n_batches = batch_ptr.size() - 1;
    if (partitioners_.size() != n_batches) {
      partitioners_.clear();
    }

    for (std::size_t k = 0; k < n_batches; ++k) {
      if (partitioners_.size() != n_batches) {
        // First run.
        partitioners_.emplace_back(std::make_unique<RowPartitioner>());
      }
      auto base_ridx = batch_ptr[k];
      auto n_samples = batch_ptr.at(k + 1) - base_ridx;
      partitioners_[k]->Reset(ctx, n_samples, base_ridx);
      CHECK_LE(n_samples, std::numeric_limits<cuda_impl::RowIndexT>::max());
    }
  }

  // Accessors
  [[nodiscard]] decltype(auto) operator[](std::size_t i) { return partitioners_[i]; }
  decltype(auto) At(std::size_t i) { return partitioners_.at(i); }
  [[nodiscard]] std::size_t Size() const { return this->partitioners_.size(); }
  decltype(auto) cbegin() const { return this->partitioners_.cbegin(); }  // NOLINT
  decltype(auto) cend() const { return this->partitioners_.cend(); }      // NOLINT
  decltype(auto) begin() const { return this->partitioners_.cbegin(); }   // NOLINT
  decltype(auto) end() const { return this->partitioners_.cend(); }       // NOLINT

  [[nodiscard]] decltype(auto) Front() { return this->partitioners_.front(); }
  [[nodiscard]] bool Empty() const { return this->partitioners_.empty(); }
};
};  // namespace xgboost::tree
