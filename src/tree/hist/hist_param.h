/**
 * Copyright 2021-2025, XGBoost Contributors
 */
#pragma once

#include <algorithm>  // for clamp, max
#include <cstddef>    // for size_t
#include <limits>     // for numeric_limits

#include "xgboost/base.h"        // for GradientPairInt64
#include "xgboost/context.h"     // for Context
#include "xgboost/parameter.h"   // for XGBoostParameter
#include "xgboost/tree_model.h"  // for RegTree

namespace xgboost::tree {
struct HistMakerTrainParam : public XGBoostParameter<HistMakerTrainParam> {
 private:
  constexpr static std::size_t NotSet() { return std::numeric_limits<std::size_t>::max(); }

  std::size_t max_cached_hist_node{NotSet()};  // NOLINT

 public:
  constexpr static std::size_t CpuDefaultNodes() { return static_cast<std::size_t>(1) << 16; }
  // Aim for 2 GiB of cached GPU histograms. Each split target contributes one pair per bin.
  constexpr static std::size_t CudaDefaultNodes(bst_bin_t n_total_bins) {
    constexpr std::size_t kBinBudget = (std::size_t{2} << 30) / sizeof(GradientPairInt64);
    return std::clamp<std::size_t>(kBinBudget / std::max<bst_bin_t>(1, n_total_bins), 1, 4096);
  }

  bool debug_synchronize{false};

  void CheckTreesSynchronized(Context const* ctx, RegTree const* local_tree) const;

  std::size_t MaxCachedHistNodes(DeviceOrd device, bst_bin_t n_total_bins) const {
    if (max_cached_hist_node != NotSet()) {
      return max_cached_hist_node;
    }
    return device.IsCPU() ? CpuDefaultNodes() : CudaDefaultNodes(n_total_bins);
  }

  // declare parameters
  DMLC_DECLARE_PARAMETER(HistMakerTrainParam) {
    DMLC_DECLARE_FIELD(debug_synchronize)
        .set_default(false)
        .describe("Check if all distributed tree are identical after tree construction.");
    DMLC_DECLARE_FIELD(max_cached_hist_node)
        .set_default(NotSet())
        .set_lower_bound(1)
        .describe("Maximum number of nodes in histogram cache.");
  }
};
}  // namespace xgboost::tree
