/**
 * Copyright 2026, XGBoost Contributors
 *
 * Packed gradient/hessian histogram helpers (LightGBM-style).
 *
 * Phase 2a: fixed 32+32 packing into one int64 per bin (overflow-safe).
 * Phase 2b: adaptive — leaf_n * num_grad_quant_bins selects 8/16/32;
 *           CUDA storage uses int32 (16+16) when bits <= 16, else int64 (32+32).
 */
#pragma once

#include <cstdint>  // for int16_t, int32_t, int64_t, uint16_t, uint32_t, uint64_t

#include "xgboost/base.h"  // for GradientPairInt64, XGBOOST_DEVICE, XGBOOST_DEV_INLINE

namespace xgboost::tree::packed_hist {

/** @brief LightGBM SetNumBitsInHistogramBin rule, with signed-safe 16-bit bound.
 *
 * LGB uses <65536 for 16-bit; our pack-16 stores signed int16, so we use
 * <32768 to avoid hess/grad truncation when demoting or accumulating.
 */
[[nodiscard]] inline std::uint8_t HistBitsForLeaf(std::uint64_t num_data_in_leaf,
                                                  int num_grad_quant_bins) {
  std::uint64_t max_stat =
      num_data_in_leaf * static_cast<std::uint64_t>(std::max(num_grad_quant_bins, 1));
  if (max_stat < 256ULL) {
    return 8;
  }
  if (max_stat < 32768ULL) {
    return 16;
  }
  return 32;
}

[[nodiscard]] XGBOOST_DEVICE inline bool Use16BitHist(std::uint8_t hist_bits) {
  return hist_bits <= 16;
}

/** @brief Pack int16 grad/hess into int32 (high=grad, low=hess). */
[[nodiscard]] XGBOOST_DEVICE inline std::int32_t Pack16(std::int16_t grad, std::int16_t hess) {
  return (static_cast<std::int32_t>(grad) << 16) |
         (static_cast<std::uint32_t>(static_cast<std::uint16_t>(hess)));
}

/** @brief Pack int32 grad/hess into int64 (high=grad, low=hess). */
[[nodiscard]] XGBOOST_DEVICE inline std::int64_t Pack32(std::int32_t grad, std::int32_t hess) {
  return (static_cast<std::int64_t>(grad) << 32) |
         (static_cast<std::uint64_t>(static_cast<std::uint32_t>(hess)));
}

[[nodiscard]] XGBOOST_DEVICE inline GradientPairInt64 Unpack16(std::int32_t packed) {
  auto g = static_cast<std::int16_t>(packed >> 16);
  auto h = static_cast<std::int16_t>(packed & 0xffff);
  return GradientPairInt64{static_cast<GradientPairInt64::ValueT>(g),
                           static_cast<GradientPairInt64::ValueT>(h)};
}

[[nodiscard]] XGBOOST_DEVICE inline GradientPairInt64 Unpack32(std::int64_t packed) {
  auto g = static_cast<std::int32_t>(packed >> 32);
  auto h = static_cast<std::int32_t>(packed & 0xffffffffLL);
  return GradientPairInt64{static_cast<GradientPairInt64::ValueT>(g),
                           static_cast<GradientPairInt64::ValueT>(h)};
}

/** @brief Pack a row gpair (int8/int16-range values in int64 containers). */
[[nodiscard]] XGBOOST_DEVICE inline std::int32_t PackGpair16(GradientPairInt64 const& g) {
  return Pack16(static_cast<std::int16_t>(g.GetQuantisedGrad()),
                static_cast<std::int16_t>(g.GetQuantisedHess()));
}

[[nodiscard]] XGBOOST_DEVICE inline std::int64_t PackGpair32(GradientPairInt64 const& g) {
  return Pack32(static_cast<std::int32_t>(g.GetQuantisedGrad()),
                static_cast<std::int32_t>(g.GetQuantisedHess()));
}

/**
 * @brief Component-wise subtract of two pack-32 words (raw int64 subtract is wrong —
 * borrow would bleed across the g/h boundary).
 */
[[nodiscard]] XGBOOST_DEVICE inline std::int64_t SubtractPacked32(std::int64_t parent,
                                                                  std::int64_t smaller) {
  auto p = Unpack32(parent);
  auto s = Unpack32(smaller);
  return Pack32(static_cast<std::int32_t>(p.GetQuantisedGrad() - s.GetQuantisedGrad()),
                static_cast<std::int32_t>(p.GetQuantisedHess() - s.GetQuantisedHess()));
}

[[nodiscard]] XGBOOST_DEVICE inline std::int32_t SubtractPacked16(std::int32_t parent,
                                                                  std::int32_t smaller) {
  auto p = Unpack16(parent);
  auto s = Unpack16(smaller);
  return Pack16(static_cast<std::int16_t>(p.GetQuantisedGrad() - s.GetQuantisedGrad()),
                static_cast<std::int16_t>(p.GetQuantisedHess() - s.GetQuantisedHess()));
}

/**
 * @brief Load one bin from a uniform int64 slot using the node's logical width.
 * Pack-16 bins occupy the first n_bins int32s of the slot.
 */
[[nodiscard]] XGBOOST_DEVICE inline GradientPairInt64 LoadPackedBin(std::int64_t const* slot,
                                                                    std::uint8_t hist_bits,
                                                                    std::size_t idx) {
  if (Use16BitHist(hist_bits)) {
    return Unpack16(reinterpret_cast<std::int32_t const*>(slot)[idx]);
  }
  return Unpack32(slot[idx]);
}

/** @brief Store one bin into a uniform int64 slot using the node's logical width. */
XGBOOST_DEVICE inline void StorePackedBin(std::int64_t* slot, std::uint8_t hist_bits,
                                          std::size_t idx, GradientPairInt64 const& g) {
  if (Use16BitHist(hist_bits)) {
    reinterpret_cast<std::int32_t*>(slot)[idx] =
        Pack16(static_cast<std::int16_t>(g.GetQuantisedGrad()),
               static_cast<std::int16_t>(g.GetQuantisedHess()));
  } else {
    slot[idx] = Pack32(static_cast<std::int32_t>(g.GetQuantisedGrad()),
                       static_cast<std::int32_t>(g.GetQuantisedHess()));
  }
}

/**
 * @brief parent - smaller → dest with possibly different logical widths (promote/demote).
 */
XGBOOST_DEVICE inline void SubtractPackedCross(std::int64_t const* parent, std::uint8_t parent_bits,
                                               std::int64_t const* smaller, std::uint8_t smaller_bits,
                                               std::int64_t* dest, std::uint8_t dest_bits,
                                               std::size_t idx) {
  auto p = LoadPackedBin(parent, parent_bits, idx);
  auto s = LoadPackedBin(smaller, smaller_bits, idx);
  StorePackedBin(dest, dest_bits, idx,
                 GradientPairInt64{p.GetQuantisedGrad() - s.GetQuantisedGrad(),
                                   p.GetQuantisedHess() - s.GetQuantisedHess()});
}

/** @brief Bytes per histogram bin in shared-memory feature groups. */
[[nodiscard]] inline std::size_t BinBytes(std::uint8_t hist_bits) {
  return Use16BitHist(hist_bits) ? sizeof(std::int32_t) : sizeof(std::int64_t);
}

}  // namespace xgboost::tree::packed_hist
