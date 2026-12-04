/**
 * Copyright 2026, XGBoost Contributors
 */
#pragma once

#include <algorithm>  // for min

#include "xgboost/base.h"  // for bst_bin_t, XGBOOST_DEVICE

namespace xgboost::tree {
// Mirror a bin within [begin, end). All three indices use the same base.
XGBOOST_DEVICE constexpr bst_bin_t RevBinIdx(bst_bin_t begin, bst_bin_t end, bst_bin_t bin) {
  return begin + (end - 1 - bin);
}

// A partition scan must leave at least one category on each side.
XGBOOST_DEVICE constexpr bst_bin_t PartitionScanSize(bst_bin_t n_bins,
                                                     bst_bin_t max_cat_threshold) {
  auto n = std::min(n_bins, max_cat_threshold);
  return n > 0 ? n - 1 : 0;
}

// The right child gets the sorted prefix. It includes the winning bin in the forward
// (missing-left) scan and excludes it in the backward (missing-right) scan.
XGBOOST_DEVICE constexpr bst_bin_t PartitionRightSize(bst_bin_t sorted_cat_pos, bool default_left) {
  return sorted_cat_pos + default_left;
}
}  // namespace xgboost::tree
