/**
 * Copyright 2017-2026, XGBoost contributors
 */
#include <thrust/transform.h>  // for transform

#include <algorithm>    // for max
#include <cmath>        // for isnan
#include <cstdint>      // for int32_t, uint32_t
#include <memory>       // for make_shared, make_unique, shared_ptr, unique_ptr
#include <string>       // for string
#include <type_traits>  // for remove_reference_t
#include <utility>      // for move
#include <vector>       // for vector

#include "../collective/communicator-inl.h"  // for IsDistributed
#include "../common/categorical.h"           // for KCatBitField
#include "../common/cuda_context.cuh"        // for CUDAContext
#include "../common/cuda_rt_utils.h"         // for SetDevice
#include "../common/device_helpers.cuh"
#include "../common/device_vector.cuh"  // for device_vector
#include "../common/hist_util.h"        // for HistogramCuts
#include "../common/nvtx_utils.h"       // for xgboost_NVTX_FN_RANGE
#include "../common/random.h"           // for ColumnSampler
#include "../common/timer.h"
#include "../data/batch_utils.h"     // for StaticBatch
#include "../data/ellpack_page.cuh"  // for EllpackPageImpl
#include "../data/ellpack_page.h"    // for EllpackPage
#include "constraints.cuh"
#include "driver.h"
#include "gpu_hist/evaluate_splits.cuh"
#include "gpu_hist/expand_entry.cuh"
#include "gpu_hist/feature_groups.cuh"  // for FeatureGroups
#include "gpu_hist/histogram.cuh"
#include "gpu_hist/low_bit_quantiser.cuh"
#include "gpu_hist/quantiser.cuh"        // for GradientQuantiser
#include "gpu_hist/row_partitioner.cuh"  // for RowPartitioner
#include "gpu_hist/sampler.cuh"          // for GradientBasedSampler
#include "hist/hist_param.h"             // for HistMakerTrainParam
#include "param.h"                       // for TrainParam
#include "tree_view.h"                   // for ScalarTreeView
#include "updater_gpu_hist.cuh"          // for MultiTargetHistMaker
#include "xgboost/base.h"                // for bst_idx_t
#include "xgboost/context.h"             // for Context
#include "xgboost/data.h"                // for DMatrix
#include "xgboost/gradient.h"            // for GradientContainer
#include "xgboost/host_device_vector.h"  // for HostDeviceVector
#include "xgboost/json.h"                // for Json
#include "xgboost/linalg.h"              // for MakeVec
#include "xgboost/logging.h"             // for CHECK_EQ, CHECK_LE, CHECK_GE
#include "xgboost/span.h"                // for Span
#include "xgboost/task.h"                // for ObjInfo
#include "xgboost/tree_model.h"          // for RegTree
#include "xgboost/tree_updater.h"        // for TreeUpdater

namespace xgboost::tree {
DMLC_REGISTRY_FILE_TAG(updater_gpu_hist);

using cuda_impl::ApproxBatch;
using cuda_impl::GoLeftOp;
using cuda_impl::HistBatch;
using xgboost::cuda_impl::StaticBatch;

namespace {
inline constexpr std::size_t kNeedCopyThreshold = 4;
}  // anonymous namespace

// GPU tree updater implementation.
struct GPUHistMakerDevice {
 private:
  std::shared_ptr<GPUHistEvaluator> evaluator_;
  Context const* ctx_;
  std::shared_ptr<common::ColumnSampler> column_sampler_;
  // Set of row partitioners, one for each batch (external memory). When the training is
  // in-core, there's only one partitioner.
  RowPartitionerBatches partitioners_;

  DeviceHistogramBuilder histogram_;
  LowBitHistograms low_bit_hist_;
  std::unique_ptr<FeatureGroups> groups16_, groups32_;
  std::uint64_t quant_iteration_{0};
  std::vector<bst_idx_t> const batch_ptr_;
  HistMakerTrainParam const* hist_param_;
  std::shared_ptr<common::HistogramCuts const> const cuts_;
  std::unique_ptr<FeatureGroups> feature_groups_;

 public:
  linalg::Matrix<GradientPairInt64> d_gpair;  // storage for gpair;

  TrainParam const param;

  std::unique_ptr<GradientQuantiserGroup> quantiser;

  dh::PinnedMemory pinned;

  std::unique_ptr<cuda_impl::Sampler> sampler;

  common::Monitor monitor;

  GPUHistMakerDevice(std::shared_ptr<GPUHistEvaluator> evaluator, Context const* ctx,
                     TrainParam _param, HistMakerTrainParam const* hist_param,
                     std::shared_ptr<common::ColumnSampler> column_sampler, MetaInfo const& info,
                     std::vector<bst_idx_t> batch_ptr,
                     std::shared_ptr<common::HistogramCuts const> cuts, bool dense_compressed)
      : evaluator_{std::move(evaluator)},
        ctx_{ctx},
        column_sampler_{std::move(column_sampler)},
        batch_ptr_{std::move(batch_ptr)},
        hist_param_{hist_param},
        cuts_{std::move(cuts)},
        feature_groups_{std::make_unique<FeatureGroups>(*cuts_, dense_compressed,
                                                        HistShmemBytes(this->ctx_->Ordinal()))},
        param{std::move(_param)},
        sampler{std::make_unique<cuda_impl::Sampler>(info.num_row_, param.subsample,
                                                     param.sampling_method)} {
    if (param.use_quantized_grad) {
      auto budget = HistShmemBytes(ctx_->Ordinal());
      groups16_ =
          std::make_unique<FeatureGroups>(*cuts_, dense_compressed, budget, sizeof(std::int32_t));
      groups32_ =
          std::make_unique<FeatureGroups>(*cuts_, dense_compressed, budget, sizeof(std::int64_t));
    }
    CHECK(column_sampler_);
    monitor.Init(std::string("GPUHistMakerDevice") + ctx_->Device().Name());
  }

  ~GPUHistMakerDevice() = default;

  // Reset values for each update iteration
  void Reset(HostDeviceVector<GradientPair> const* dh_gpair, DMatrix* p_fmat) {
    this->monitor.Start(__func__);
    curt::SetDevice(ctx_->Ordinal());

    auto const& info = p_fmat->Info();

    if (param.use_quantized_grad) {
      CHECK(!collective::IsDistributed()) << "Low-bit GPU hist requires a single GPU.";
      auto scales =
          DiscretizeGradientsToInt(ctx_, dh_gpair->ConstDeviceSpan(), param.num_grad_quant_bins,
                                   param.stochastic_rounding, quant_iteration_++, &d_gpair);
      this->quantiser = std::make_unique<GradientQuantiserGroup>();
      MakeLowBitQuantiserGroup(ctx_, scales, quantiser.get());
      low_bit_hist_.Reset(cuts_->TotalBins(),
                          hist_param_->MaxCachedHistNodes(ctx_->Device(), cuts_->TotalBins()));
    } else {
      this->quantiser = std::make_unique<GradientQuantiserGroup>(
          ctx_, linalg::MakeVec(this->ctx_->Device(), dh_gpair->ConstDeviceSpan()));
      auto gpair =
          linalg::MakeTensorView(this->ctx_, dh_gpair->ConstDeviceSpan(), dh_gpair->Size(), 1);
      CalcQuantizedGpairs(this->ctx_, gpair, this->quantiser->DeviceSpan(), &this->d_gpair);
    }

    /**
     * Sampling
     */
    auto gpairs = this->d_gpair.View(this->ctx_->Device());
    this->sampler->Sample(ctx_, gpairs, this->quantiser->DeviceSpan());
    p_fmat->Info().feature_types.SetDevice(ctx_->Device());

    /**
     * Initialize the partitioners
     */
    this->partitioners_.Reset(this->ctx_, this->batch_ptr_);

    /**
     * Initialize the evaluator
     */
    this->column_sampler_->Init(ctx_, info.num_col_, info.feature_weights, param.colsample_bynode,
                                param.colsample_bylevel, param.colsample_bytree);
    this->evaluator_->Reset(this->ctx_, cuts_->cut_ptrs_.ConstDeviceSpan(), cuts_->TotalBins(),
                            info.feature_types.ConstDeviceSpan(), cuts_->HasCategorical(),
                            this->param, 1);

    /**
     * Other initializations
     */
    this->histogram_.Reset(
        ctx_, this->hist_param_->MaxCachedHistNodes(ctx_->Device(), cuts_->TotalBins()),
        cuts_->TotalBins(), false);
    this->monitor.Stop(__func__);
  }

  void EvaluateSplits(DMatrix const* p_fmat, RegTree const& tree,
                      std::vector<GPUExpandEntry> const& candidates,
                      common::Span<GPUExpandEntry> h_out) {
    cuda_impl::EvaluateSplits(this->ctx_, p_fmat, *this->cuts_, *this->quantiser, this->param,
                              this->column_sampler_.get(), &this->histogram_,
                              this->evaluator_.get(), tree, candidates, h_out,
                              param.use_quantized_grad ? &low_bit_hist_ : nullptr);
    low_bit_hist_.Trim();
  }

  std::uint8_t BitsForRows(bst_idx_t rows) const {
    // Gradient-based sampling reweights retained rows and can exceed the original row bound.
    if (param.subsample < 1 && param.sampling_method == TrainParam::kGradientBased) {
      return 64;
    }
    auto bits = packed_hist::HistBitsForLeaf(rows, param.num_grad_quant_bins);
    if (param.force_packed_hist_bits != 0) {
      CHECK(param.force_packed_hist_bits == 16 || param.force_packed_hist_bits == 32)
          << "force_packed_hist_bits must be 0, 16, or 32.";
      CHECK_GE(param.force_packed_hist_bits, bits) << "Forced histogram width would risk overflow.";
      return param.force_packed_hist_bits;
    }
    return bits;
  }

  // Keep main's batched construction. Each launch groups nodes of the same physical width.
  template <typename Bin>
  void BuildLowBitBatch(EllpackAccessor const& acc, std::int32_t page,
                        std::vector<bst_node_t> const& nodes, FeatureGroups const& groups) {
    std::vector<common::Span<cuda_impl::RowIndexT const>> rows;
    std::vector<common::Span<Bin>> hists;
    for (auto id : nodes) {
      auto hist = low_bit_hist_.Get(id);
      auto bits = std::max<int>(16, hist.bits);
      if (bits != sizeof(Bin) * 4) {
        continue;
      }
      auto indices = partitioners_.At(page)->GetRows(id);
      if (!indices.empty()) {
        rows.push_back(indices);
        hists.emplace_back(reinterpret_cast<Bin*>(hist.words), cuts_->TotalBins());
      }
    }
    if (!rows.empty()) {
      auto gpairs = d_gpair.View(ctx_->Device());
      if constexpr (std::is_same_v<Bin, GradientPairInt64>) {
        histogram_.BuildHistogram(ctx_, acc, groups, gpairs, rows, hists);
      } else {
        histogram_.BuildPackedHistogram(ctx_, acc, groups, gpairs, rows, hists);
      }
    }
  }

  // Build histograms for all the nodes in one kernel launch.
  void BuildHist(EllpackPage const& page, std::int32_t k,
                 std::vector<bst_node_t> const& build_nidx) {
    monitor.Start(__func__);
    if (param.use_quantized_grad) {
      auto acc = page.Impl()->GetDeviceEllpack(ctx_, {});
      BuildLowBitBatch<std::int32_t>(acc, k, build_nidx, *groups16_);
      BuildLowBitBatch<std::int64_t>(acc, k, build_nidx, *groups32_);
      BuildLowBitBatch<GradientPairInt64>(acc, k, build_nidx, *feature_groups_);
      monitor.Stop(__func__);
      return;
    }
    std::vector<common::Span<GradientPairInt64>> h_hists;
    std::vector<common::Span<cuda_impl::RowIndexT const>> h_ridxs;
    for (auto nidx : build_nidx) {
      auto d_ridx = partitioners_.At(k)->GetRows(nidx);
      if (d_ridx.empty()) {
        // An external memory page or a row-split worker can have no rows for a node.
        continue;
      }
      h_ridxs.push_back(d_ridx);
      h_hists.push_back(histogram_.GetNodeHistogram(nidx));
    }
    if (h_ridxs.empty()) {
      monitor.Stop(__func__);
      return;
    }

    auto acc = page.Impl()->GetDeviceEllpack(this->ctx_, {});
    auto gpair = this->d_gpair.View(this->ctx_->Device());
    this->histogram_.BuildHistogram(ctx_, acc, *feature_groups_, gpair, h_ridxs, h_hists);
    monitor.Stop(__func__);
  }

  void ReduceHist(DMatrix* p_fmat, cuda_impl::HistogramNodes const& nodes) {
    if (nodes.parents.empty()) {
      return;
    }
    this->monitor.Start(__func__);

    // Reduce all in one go
    // This gives much better latency in a distributed setting when processing a large batch
    if (!param.use_quantized_grad) {
      this->histogram_.AllReduceHist(ctx_, nodes.build.front(), nodes.build.size());
    }
    // Perform subtraction for sibling nodes
    auto need_build =
        param.use_quantized_grad
            ? low_bit_hist_.Subtract(ctx_, nodes.parents, nodes.build, nodes.siblings)
            : this->histogram_.SubtractHist(ctx_, nodes.parents, nodes.build, nodes.siblings);
    if (need_build.empty()) {
      this->monitor.Stop(__func__);
      return;
    }

    // Build the nodes that can not obtain the histogram using subtraction. This is the slow path.
    std::int32_t k = 0;
    for (auto const& page : p_fmat->GetBatches<EllpackPage>(ctx_, StaticBatch(true))) {
      this->BuildHist(page, k, need_build);
      ++k;
    }
    if (!param.use_quantized_grad) {
      for (auto nidx : need_build) {
        this->histogram_.AllReduceHist(ctx_, nidx, 1);
      }
    }
    this->monitor.Stop(__func__);
  }

  // Heuristic to avoid copying the data batch.
  [[nodiscard]] bool NeedCopy(DMatrix* p_fmat,
                              common::Span<GPUExpandEntry const> candidates) const {
    if (p_fmat->SingleColBlock()) {
      return true;  // use default if it's in-core
    }
    bst_idx_t n_total_samples = p_fmat->Info().num_row_;
    bst_idx_t n_samples = 0;
    for (auto const& c : candidates) {
      for (auto const& part : this->partitioners_) {
        n_samples += part->GetRows(c.nidx).size();
      }
    }
    // avoid copy if the kernel is small.
    return n_samples * kNeedCopyThreshold > n_total_samples;
  }

  // Update position and build histogram. We merge these two functions for external
  // memory, where we want to bundle as many computation as possible for each data read.
  void PartitionAndBuildHist(DMatrix* p_fmat, common::Span<GPUExpandEntry const> expand_set,
                             common::Span<GPUExpandEntry const> candidates, RegTree const* p_tree) {
    if (expand_set.empty()) {
      return;
    }
    monitor.Start(__func__);
    CHECK_LE(candidates.size(), expand_set.size());

    // Update all the nodes if working with external memory, this saves us from working
    // with the finalize position call, which adds an additional iteration and requires
    // special handling for row index.
    bool const is_single_block = p_fmat->SingleColBlock();

    // Prepare for update partition
    auto partitions = is_single_block ? candidates : expand_set;

    // Prepare for build hist
    auto hist_nodes = cuda_impl::AssignNodes(*p_tree, candidates);
    auto prefetch_copy = !hist_nodes.build.empty() && this->NeedCopy(p_fmat, candidates);

    if (!param.use_quantized_grad) {
      this->histogram_.AllocateChildren(ctx_, hist_nodes.parents, hist_nodes.build,
                                        hist_nodes.siblings);
    }

    monitor.Start("Partition-BuildHist");

    std::int32_t k{0};
    for (auto const& page : p_fmat->GetBatches<EllpackPage>(ctx_, StaticBatch(prefetch_copy))) {
      page.Impl()->Visit(ctx_, {}, [&](auto&& d_acc) {
        using Acc = std::remove_reference_t<decltype(d_acc)>;
        using GoLeft = GoLeftOp<Acc>;
        auto go_left = GoLeft{d_acc, evaluator_->GetCategories()};

        // Partition rows.
        monitor.Start("UpdatePositionBatch");
        partitioners_.At(k)->UpdatePositionBatch(ctx_, *p_tree, partitions, go_left);
        monitor.Stop("UpdatePositionBatch");

        if (param.use_quantized_grad && k == 0) {
          // Multi-page construction starts before later pages have been partitioned.
          // The dataset row count is a safe upper bound across all pages.
          auto bits_for_node = [&](bst_node_t id) {
            auto rows = partitioners_.Size() == 1 ? partitioners_.At(k)->GetRows(id).size()
                                                  : p_fmat->Info().num_row_;
            return BitsForRows(rows);
          };
          std::vector<LowBitHistograms::Allocation> batch;
          batch.reserve(2 * hist_nodes.parents.size());
          for (std::size_t i = 0; i < hist_nodes.parents.size(); ++i) {
            auto built = hist_nodes.build[i], sibling = hist_nodes.siblings[i];
            batch.push_back({built, bits_for_node(built)});
            batch.push_back({sibling, bits_for_node(sibling), hist_nodes.parents[i]});
          }
          low_bit_hist_.Allocate(ctx_, batch);
        }
        // Build histograms.
        this->BuildHist(page, k, hist_nodes.build);
      });
      ++k;
    }

    monitor.Stop("Partition-BuildHist");

    this->ReduceHist(p_fmat, hist_nodes);

    monitor.Stop(__func__);
  }

  template <typename Accessor>
  struct FinalizeOp {
    common::Span<RegTree::Node const> nodes;
    common::Span<RegTree::CategoricalSplitMatrix::Segment const> segments;
    common::Span<CatWordT const> categories;
    GoLeftOp<Accessor> go_left;
    cuda_impl::EncodeOp encode_op;

    __device__ auto operator()(bst_idx_t row_id, bst_node_t nidx) const {
      while (!nodes[nidx].IsLeaf()) {
        auto const& node = nodes[nidx];
        common::Span<CatWordT const> cats;
        if (!segments.empty()) {
          auto segment = segments[nidx];
          cats = categories.subspan(segment.beg, segment.size);
        }
        auto left = go_left(row_id, node.SplitIndex(), node.SplitCond(), node.DefaultLeft(), cats);
        nidx = left ? node.LeftChild() : node.RightChild();
      }
      return encode_op(row_id, nidx);
    }
  };

  // After tree update is finished, update the position of all training
  // instances to their final leaf. This information is used later to update the
  // prediction cache
  void FinalisePosition(DMatrix* p_fmat, RegTree const* p_tree,
                        HostDeviceVector<bst_node_t>* p_out_position) {
    xgboost_NVTX_FN_RANGE();

    p_out_position->SetDevice(ctx_->Device());
    p_out_position->Resize(p_fmat->Info().num_row_);
    auto d_out_position = p_out_position->DeviceSpan();

    auto gpair = this->d_gpair.View(this->ctx_->Device());

    if (!p_fmat->SingleColBlock()) {
      for (std::size_t k = 0; k < partitioners_.Size(); ++k) {
        auto& part = partitioners_.At(k);
        CHECK_EQ(part->GetNumNodes(), p_tree->NumNodes());
        auto base_ridx = batch_ptr_[k];
        auto n_samples = batch_ptr_.at(k + 1) - base_ridx;
        part->FinalisePosition(ctx_, d_out_position.subspan(base_ridx, n_samples), base_ridx,
                               cuda_impl::EncodeOp{gpair});
      }
      return;
    }

    auto stream = ctx_->CUDACtx()->Stream();
    dh::CachingDeviceUVector<RegTree::Node> nodes;
    dh::CopyTo(p_tree->GetNodes(DeviceOrd::CPU()), &nodes, stream);
    dh::CachingDeviceUVector<RegTree::CategoricalSplitMatrix::Segment> segments;
    dh::CachingDeviceUVector<CatWordT> categories;
    if (p_tree->HasCategoricalSplit()) {
      dh::CopyTo(p_tree->GetSplitCategoriesPtr(), &segments, stream);
      dh::CopyTo(p_tree->GetSplitCategories(DeviceOrd::CPU()), &categories, stream);
    }
    auto ft = p_fmat->Info().feature_types.ConstDeviceSpan();
    for (auto const& page : p_fmat->GetBatches<EllpackPage>(ctx_, StaticBatch(true))) {
      page.Impl()->Visit(ctx_, ft, [&](auto&& d_matrix) {
        partitioners_.Front()->FinalisePosition(
            ctx_, d_out_position, page.BaseRowId(),
            FinalizeOp<std::remove_reference_t<decltype(d_matrix)>>{dh::ToSpan(nodes),
                                                                    dh::ToSpan(segments),
                                                                    dh::ToSpan(categories),
                                                                    {d_matrix},
                                                                    cuda_impl::EncodeOp{gpair}});
      });
    }
  }

  void ApplySplit(std::vector<GPUExpandEntry> const& candidates, RegTree* p_tree) {
    auto weights = this->evaluator_->GetHostNodeWeights();
    for (auto const& candidate : candidates) {
      // Sanity check - have we created a leaf with no training instances?
      if (!collective::IsDistributed() && partitioners_.Size() == 1) {
        CHECK(partitioners_.Front()->GetRows(candidate.nidx).size() > 0)
            << "No training instances in this leaf!";
      }

      auto const& split = candidate.split;
      common::Span<CatWordT const> cat_bits;
      if (split.IsCategorical()) {
        // should be set to nan in evaluation split.
        CHECK(common::CheckNAN(candidate.fvalue));
        cat_bits = this->evaluator_->GetHostCategories()[candidate.nidx];
        auto n_words =
            common::CatBitField::ComputeStorageSize(cuts_->FeatureBins(candidate.findex));
        CHECK_LE(n_words, cat_bits.size());
        cat_bits = cat_bits.subspan(0, n_words);
      } else {
        CHECK(!common::CheckNAN(candidate.fvalue));
      }
      auto nidx = candidate.nidx;
      p_tree->Expand(
          {SplitInfo{nidx, static_cast<bst_feature_t>(candidate.findex), candidate.fvalue,
                     split.dir == kLeftDir, cat_bits},
           {weights.Base(nidx)[0], static_cast<float>(candidate.left_hess + candidate.right_hess)},
           {weights.Left(nidx)[0], static_cast<float>(candidate.left_hess)},
           {weights.Right(nidx)[0], static_cast<float>(candidate.right_hess)},
           split.loss_chg});
    }
    this->evaluator_->ApplyTreeSplit(ctx_, p_tree, candidates);
  }

  GPUExpandEntry InitRoot(DMatrix* p_fmat, RegTree* p_tree) {
    this->monitor.Start(__func__);
    constexpr bst_node_t kRootNIdx = RegTree::kRoot;
    this->evaluator_->AllocNodeSum(kRootNIdx);
    cuda_impl::CalcRootSum(ctx_, this->d_gpair.View(ctx_->Device()),
                           this->evaluator_->GetNodeSum(kRootNIdx));
    if (param.use_quantized_grad) {
      low_bit_hist_.Allocate(ctx_, {{kRootNIdx, BitsForRows(p_fmat->Info().num_row_)}});
    } else {
      histogram_.AllocateHistograms(ctx_, {kRootNIdx});
    }
    std::int32_t k = 0;
    CHECK_EQ(p_fmat->NumBatches(), this->partitioners_.Size());
    for (auto const& page : p_fmat->GetBatches<EllpackPage>(ctx_, StaticBatch(true))) {
      this->BuildHist(page, k, {kRootNIdx});
      ++k;
    }
    if (!param.use_quantized_grad) {
      this->histogram_.AllReduceHist(ctx_, kRootNIdx, 1);
    }

    // Generate first split
    auto entry = this->pinned.GetSpan<GPUExpandEntry>(1);
    this->EvaluateSplits(p_fmat, *p_tree, {}, entry);
    auto weight = this->evaluator_->GetHostNodeWeights().Base(kRootNIdx)[0];
    p_tree->SetRoot(weight, static_cast<float>(entry[0].left_hess + entry[0].right_hess));

    this->monitor.Stop(__func__);
    return entry[0];
  }

  void RenewTreeLeaf(RegTree* p_tree, HostDeviceVector<GradientPair> const& original,
                     HostDeviceVector<bst_node_t> const& position) {
    this->monitor.Start(__func__);
    original.SetDevice(this->ctx_->Device());
    position.SetDevice(this->ctx_->Device());

    auto n_nodes = static_cast<std::size_t>(p_tree->NumNodes());
    dh::device_vector<GradientPairPrecise> d_sums(n_nodes);
    thrust::fill_n(this->ctx_->CUDACtx()->CTP(), d_sums.begin(), n_nodes, GradientPairPrecise{});
    auto* d_sums_ptr = d_sums.data().get();
    auto d_gpair = original.ConstDeviceSpan();
    auto d_pos = position.ConstDeviceSpan();
    CHECK_EQ(d_gpair.size(), d_pos.size());

    dh::LaunchN(d_pos.size(), this->ctx_->CUDACtx()->Stream(), [=] __device__(std::size_t i) {
      auto encoded = d_pos[i];
      if (!SamplePosition::IsValid(encoded)) {
        return;
      }
      auto nidx = SamplePosition::Decode(encoded);
      auto g = d_gpair[i];
      dh::AtomicAddGpair(d_sums_ptr + nidx, GradientPairPrecise{g.GetGrad(), g.GetHess()});
    });

    std::vector<GradientPairPrecise> h_sums(n_nodes);
    dh::safe_cuda(cudaMemcpyAsync(h_sums.data(), d_sums.data().get(),
                                  n_nodes * sizeof(GradientPairPrecise), cudaMemcpyDeviceToHost,
                                  this->ctx_->CUDACtx()->Stream()));
    this->ctx_->CUDACtx()->Stream().Sync();

    auto tree = p_tree->HostScView();
    for (bst_node_t nidx = 0; nidx < static_cast<bst_node_t>(n_nodes); ++nidx) {
      if (!tree.IsLeaf(nidx)) {
        continue;
      }
      auto weight = CalcWeight(this->param, h_sums[nidx]);
      p_tree->Stat(nidx).sum_hess = static_cast<float>(h_sums[nidx].GetHess());
      p_tree->Stat(nidx).base_weight = weight;
    }
    this->monitor.Stop(__func__);
  }

  void UpdateTree(HostDeviceVector<GradientPair>* gpair_all, DMatrix* p_fmat, RegTree* p_tree,
                  HostDeviceVector<bst_node_t>* p_out_position) {
    Driver<GPUExpandEntry> driver{param, 1, 1, cuda_impl::kMaxNodeBatchSize};

    this->Reset(gpair_all, p_fmat);
    driver.Push({this->InitRoot(p_fmat, p_tree)});

    while (true) {
      auto [accepted, evaluate] = driver.Pop();
      if (accepted.empty()) {
        break;
      }
      this->ApplySplit(accepted, p_tree);
      auto new_candidates = pinned.GetSpan(evaluate.size() * 2, GPUExpandEntry{});
      this->PartitionAndBuildHist(p_fmat, accepted, evaluate, p_tree);

      this->EvaluateSplits(p_fmat, *p_tree, evaluate, new_candidates);

      driver.Push(new_candidates.begin(), new_candidates.end());
    }
    // Row partitioner can have lesser nodes than the tree since we skip some leaf
    // nodes. These nodes are handled in the `FinalisePosition` call. However, a leaf can
    // be spliable before evaluation but invalid after evaluation as we have more
    // restrictions like min loss change after evalaution. Therefore, the check condition
    // is greater than or equal to.
    if (p_fmat->SingleColBlock()) {
      CHECK_GE(p_tree->NumNodes(), this->partitioners_.Front()->GetNumNodes());
    }
    this->FinalisePosition(p_fmat, p_tree, p_out_position);
    if (param.use_quantized_grad && param.quant_train_renew_leaf) {
      RenewTreeLeaf(p_tree, *gpair_all, *p_out_position);
    }
    p_tree->FinalizeLeaves(param.learning_rate);
  }
};

std::pair<std::shared_ptr<common::HistogramCuts const>, bool> InitBatchCuts(
    Context const* ctx, DMatrix* p_fmat, BatchParam const& batch) {
  std::shared_ptr<common::HistogramCuts const> cuts;

  std::int32_t dense_compressed = -1;
  for (auto const& page : p_fmat->GetBatches<EllpackPage>(ctx, batch)) {
    cuts = page.Impl()->CutsShared();
    CHECK(cuts->cut_values_.DeviceCanRead());
    if (dense_compressed != -1) {
      CHECK_EQ(page.Impl()->IsDenseCompressed(), static_cast<bool>(dense_compressed));
    }
    dense_compressed = page.Impl()->IsDenseCompressed();
  }
  CHECK(cuts);
  return {cuts, static_cast<bool>(dense_compressed)};
}

class GPUHistMaker : public TreeUpdater {
 public:
  explicit GPUHistMaker(Context const* ctx)
      : TreeUpdater(ctx), column_sampler_{std::make_shared<common::ColumnSampler>()} {}
  std::set<std::string> Configure(const Args& args) override {
    // Used in test to count how many configurations are performed
    LOG(DEBUG) << "[GPU Hist]: Configure";
    auto used = UpdateAndGetUsedParameters(&hist_maker_param_, args);
    initialised_ = false;

    monitor_.Init("updater_gpu_hist");
    return used;
  }

  void LoadConfig(Json const& in) override {
    auto const& config = get<Object const>(in);
    FromJson(config.at("hist_train_param"), &this->hist_maker_param_);
    initialised_ = false;
  }
  void SaveConfig(Json* p_out) const override {
    auto& out = *p_out;
    out["hist_train_param"] = ToJson(hist_maker_param_);
  }

  ~GPUHistMaker() override { dh::GlobalMemoryLogger().Log(); }

  void Update(TrainParam const* param, GradientContainer* in_gpair, DMatrix* p_fmat,
              common::Span<HostDeviceVector<bst_node_t>> out_position,
              std::vector<RegTree*> const& trees) override {
    monitor_.Start(__func__);
    in_gpair->gpair.SetDevice(this->ctx_->Device());

    // build tree
    std::size_t t_idx{0};
    for (xgboost::RegTree* p_tree : trees) {
      if (in_gpair->HasValueGrad()) {
        CHECK(p_tree->IsMultiTarget());
      }
      this->InitData(param, p_fmat);
      if (p_tree->IsMultiTarget()) {
        CHECK(!param->use_quantized_grad) << "Low-bit GPU hist requires scalar leaves.";
        p_mtimpl_->UpdateTree(in_gpair, p_fmat, p_tree, &out_position[t_idx]);
      } else {
        CHECK_EQ(in_gpair->gpair.Shape(1), 1);
        p_scimpl_->UpdateTree(in_gpair->gpair.Data(), p_fmat, p_tree, &out_position[t_idx]);
      }
      this->hist_maker_param_.CheckTreesSynchronized(ctx_, p_tree);
      ++t_idx;
    }
    monitor_.Stop(__func__);
  }

  void InitDataOnce(TrainParam const* param, DMatrix* p_fmat) {
    monitor_.Start(__func__);
    CHECK_GE(ctx_->Ordinal(), 0) << "Must have at least one device";

    curt::SetDevice(ctx_->Ordinal());
    p_fmat->Info().feature_types.SetDevice(ctx_->Device());

    auto batch = HistBatch(*param);
    auto [cuts, dense_compressed] = InitBatchCuts(ctx_, p_fmat, batch);
    auto batch_ptr = p_fmat->BatchPtr();

    this->p_scimpl_ = std::make_unique<GPUHistMakerDevice>(
        std::make_shared<GPUHistEvaluator>(), ctx_, *param, &hist_maker_param_, column_sampler_,
        p_fmat->Info(), batch_ptr, cuts, dense_compressed);
    this->p_mtimpl_ = std::make_unique<cuda_impl::MultiTargetHistMaker>(
        this->ctx_, *param, &hist_maker_param_, this->column_sampler_, batch_ptr, cuts,
        dense_compressed);

    initialised_ = true;
    monitor_.Stop(__func__);
  }

  void InitData(TrainParam const* param, DMatrix* dmat) {
    monitor_.Start(__func__);
    if (!initialised_) {
      this->InitDataOnce(param, dmat);
    }
    CHECK(hist_maker_param_.GetInitialised());
    monitor_.Stop(__func__);
  }

  [[nodiscard]] char const* Name() const override { return "grow_gpu_hist"; }

 private:
  bool initialised_{false};

  // Scalar tree implementation
  std::unique_ptr<GPUHistMakerDevice> p_scimpl_;
  // Vector tree implementation
  std::unique_ptr<cuda_impl::MultiTargetHistMaker> p_mtimpl_;

  HistMakerTrainParam hist_maker_param_;

  common::Monitor monitor_;
  std::shared_ptr<common::ColumnSampler> column_sampler_;
};

XGBOOST_REGISTER_TREE_UPDATER(GPUHistMaker, "grow_gpu_hist")
    .describe("Grow tree with GPU.")
    .set_body([](Context const* ctx, ObjInfo const*) { return new GPUHistMaker(ctx); });

class GPUGlobalApproxMaker : public TreeUpdater {
 public:
  explicit GPUGlobalApproxMaker(Context const* ctx, ObjInfo const* task)
      : TreeUpdater(ctx),
        column_sampler_{std::make_shared<common::ColumnSampler>()},
        task_{task} {};
  std::set<std::string> Configure(Args const& args) override {
    // Used in test to count how many configurations are performed
    LOG(DEBUG) << "[GPU Approx]: Configure";
    auto used = UpdateAndGetUsedParameters(&hist_maker_param_, args);
    initialised_ = false;

    monitor_.Init(this->Name());
    return used;
  }

  void LoadConfig(Json const& in) override {
    auto const& config = get<Object const>(in);
    FromJson(config.at("hist_train_param"), &this->hist_maker_param_);
    initialised_ = false;
  }
  void SaveConfig(Json* p_out) const override {
    auto& out = *p_out;
    out["hist_train_param"] = ToJson(hist_maker_param_);
  }
  ~GPUGlobalApproxMaker() override { dh::GlobalMemoryLogger().Log(); }

  void Update(TrainParam const* param, GradientContainer* in_gpair, DMatrix* p_fmat,
              common::Span<HostDeviceVector<bst_node_t>> out_position,
              const std::vector<RegTree*>& trees) override {
    monitor_.Start(__func__);

    this->InitDataOnce();
    CHECK(!param->use_quantized_grad) << "Low-bit training requires tree_method=hist.";
    auto gpair = in_gpair->Grad();
    // build tree
    hess_.resize(gpair->Size());
    auto hess = dh::ToSpan(hess_);

    gpair->SetDevice(ctx_->Device());
    auto d_gpair = gpair->Data()->ConstDeviceSpan();
    auto cuctx = ctx_->CUDACtx();
    thrust::transform(cuctx->CTP(), dh::tcbegin(d_gpair), dh::tcend(d_gpair), dh::tbegin(hess),
                      [=] XGBOOST_DEVICE(GradientPair const& g) { return g.GetHess(); });

    auto const& info = p_fmat->Info();
    info.feature_types.SetDevice(ctx_->Device());

    auto batch = ApproxBatch(*param, hess, *task_);
    auto [cuts, dense_compressed] = InitBatchCuts(ctx_, p_fmat, batch);
    auto batch_ptr = p_fmat->BatchPtr();
    batch.regen = false;  // Regen only at the beginning of the iteration.

    this->maker_ = std::make_unique<GPUHistMakerDevice>(
        evaluator_, ctx_, *param, &hist_maker_param_, column_sampler_, p_fmat->Info(), batch_ptr,
        cuts, dense_compressed);

    std::size_t t_idx{0};
    for (xgboost::RegTree* tree : trees) {
      this->UpdateTree(gpair->Data(), p_fmat, tree, &out_position[t_idx]);
      this->hist_maker_param_.CheckTreesSynchronized(ctx_, tree);
      ++t_idx;
    }

    monitor_.Stop(__func__);
  }

  void InitDataOnce() {
    if (this->initialised_) {
      return;
    }

    monitor_.Start(__func__);
    CHECK(ctx_->IsCUDA()) << error::InvalidCUDAOrdinal();
    evaluator_ = std::make_shared<GPUHistEvaluator>();

    initialised_ = true;
    monitor_.Stop(__func__);
  }

  void InitData() {
    this->InitDataOnce();
    CHECK(hist_maker_param_.GetInitialised());
  }

  void UpdateTree(HostDeviceVector<GradientPair>* gpair, DMatrix* p_fmat, RegTree* p_tree,
                  HostDeviceVector<bst_node_t>* p_out_position) {
    monitor_.Start("InitData");
    this->InitData();
    monitor_.Stop("InitData");

    gpair->SetDevice(ctx_->Device());
    maker_->UpdateTree(gpair, p_fmat, p_tree, p_out_position);
  }

  [[nodiscard]] char const* Name() const override { return "grow_gpu_approx"; }

 private:
  bool initialised_{false};

  HistMakerTrainParam hist_maker_param_;
  dh::device_vector<float> hess_;
  std::shared_ptr<common::ColumnSampler> column_sampler_;
  // Approx refreshes the cuts each round. The evaluator can reuse its constraint tables.
  std::shared_ptr<GPUHistEvaluator> evaluator_;
  std::unique_ptr<GPUHistMakerDevice> maker_;

  ObjInfo const* task_{nullptr};

  common::Monitor monitor_;
};

XGBOOST_REGISTER_TREE_UPDATER(GPUApproxMaker, "grow_gpu_approx")
    .describe("Grow tree with GPU.")
    .set_body([](Context const* ctx, ObjInfo const* task) {
      return new GPUGlobalApproxMaker(ctx, task);
    });
}  // namespace xgboost::tree
