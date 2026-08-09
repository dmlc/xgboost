/**
 * Copyright 2026, XGBoost Contributors
 *
 * LightGBM-style low-bit gradient/hessian quantization for GPU hist.
 *
 * Phase 1: emit per-row int8 g/h widened into GradientPairInt64.
 * Phase 2: hist build packs g/h (16+16 or 32+32) for one atomic per bin in
 * shared memory, then expands to GradientPairInt64 for split eval. Adaptive
 * leaf hist bit width via packed_hist::HistBitsForLeaf.
 * A GradientQuantiser is built with to_floating_point = {grad_scale, hess_scale}
 * so split evaluation decodes via sum_int * scale (no high-bit CreateRoundingFactor).
 */
#pragma once

#include <cstdint>  // for uint64_t

#include "quantiser.cuh"                   // for GradientQuantiser, GradientQuantiserGroup
#include "xgboost/base.h"                  // for GradientPair, GradientPairInt64
#include "xgboost/context.h"               // for Context
#include "xgboost/host_device_vector.h"
#include "xgboost/linalg.h"  // for Matrix
#include "xgboost/span.h"    // for Span

namespace xgboost::tree {

struct LowBitQuantResult {
  double grad_scale{1.0};
  double hess_scale{1.0};
};

/**
 * @brief Quantize float g/h into int8, widen into GradientPairInt64, return scales.
 *
 * Scales match LightGBM:
 *   grad_scale = max|g| / (num_grad_quant_bins / 2)
 *   hess_scale = max|h| / num_grad_quant_bins
 */
LowBitQuantResult DiscretizeGradientsToInt(
    Context const* ctx, common::Span<GradientPair const> gpair_in, int num_grad_quant_bins,
    bool stochastic_rounding, std::uint64_t seed, linalg::Matrix<GradientPairInt64>* p_out);

/**
 * @brief Build a GradientQuantiser whose ToFloatingPoint multiplies by LGB scales.
 *
 * to_fixed_point is the reciprocal so sampler re-quantization stays consistent.
 */
inline GradientQuantiser MakeLowBitQuantiser(LowBitQuantResult const& scales) {
  GradientPairPrecise to_float{scales.grad_scale, scales.hess_scale};
  GradientPairPrecise to_fixed{1.0 / scales.grad_scale, 1.0 / scales.hess_scale};
  return GradientQuantiser{to_fixed, to_float};
}

/** @brief Single-target convenience: fill a one-element GradientQuantiserGroup. */
void MakeLowBitQuantiserGroup(Context const* ctx, LowBitQuantResult const& scales,
                              GradientQuantiserGroup* out);

/**
 * @brief Legacy MVP: in-place dequantize-to-float (kept for unit tests of rounding).
 */
void ApplyLowBitGradientQuantization(Context const* ctx, common::Span<GradientPair> gpair,
                                     int num_grad_quant_bins, bool stochastic_rounding,
                                     std::uint64_t seed);

inline void ApplyLowBitGradientQuantization(Context const* ctx,
                                            HostDeviceVector<GradientPair>* gpair,
                                            int num_grad_quant_bins, bool stochastic_rounding,
                                            std::uint64_t seed) {
  gpair->SetDevice(ctx->Device());
  ApplyLowBitGradientQuantization(ctx, gpair->DeviceSpan(), num_grad_quant_bins,
                                  stochastic_rounding, seed);
}

}  // namespace xgboost::tree
