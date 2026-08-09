/**
 * Copyright 2026, XGBoost Contributors
 */
#include "low_bit_quantiser.cuh"

#include <thrust/iterator/transform_iterator.h>  // for make_transform_iterator

#include <cmath>    // for fabs
#include <cstdint>  // for int8_t, uint64_t

#include <cuda/functional>  // for plus

#include "../../collective/aggregator.h"
#include "../../common/cuda_context.cuh"  // for CUDAContext
#include "../../common/device_helpers.cuh"
#include "../../common/linalg_op.cuh"  // for tbegin

namespace xgboost::tree {
namespace {
struct AbsMaxPair {
  double grad{0.0};
  double hess{0.0};
};

XGBOOST_DEVICE AbsMaxPair operator+(AbsMaxPair const& a, AbsMaxPair const& b) {
  return {a.grad > b.grad ? a.grad : b.grad, a.hess > b.hess ? a.hess : b.hess};
}

struct ToAbsMax {
  XGBOOST_DEVICE AbsMaxPair operator()(GradientPair const& g) const {
    return {static_cast<double>(fabsf(g.GetGrad())), static_cast<double>(fabsf(g.GetHess()))};
  }
};

XGBOOST_DEVICE float HashToUnitFloat(std::uint64_t x) {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  x ^= x >> 31;
  constexpr float kScale = 1.0f / static_cast<float>(1ULL << 24);
  return (static_cast<float>((x >> 40) & 0xffffffu) + 0.5f) * kScale;
}

XGBOOST_DEVICE std::int8_t QuantizeSignedInt(float value, double inv_scale, float rnd,
                                             bool stochastic) {
  double scaled = static_cast<double>(value) * inv_scale;
  if (stochastic) {
    if (value >= 0.0f) {
      scaled += static_cast<double>(rnd);
    } else {
      scaled -= static_cast<double>(rnd);
    }
  } else if (value >= 0.0f) {
    scaled += 0.5;
  } else {
    scaled -= 0.5;
  }
  return static_cast<std::int8_t>(scaled);
}

XGBOOST_DEVICE std::int8_t QuantizeHessInt(float value, double inv_scale, float rnd,
                                           bool stochastic) {
  double scaled = static_cast<double>(value) * inv_scale;
  if (stochastic) {
    scaled += static_cast<double>(rnd);
  } else {
    scaled += 0.5;
  }
  auto q = static_cast<std::int8_t>(scaled);
  if (value > 0.0f && q == 0) {
    q = 1;
  }
  return q;
}

struct Scales {
  double max_grad;
  double max_hess;
  double grad_scale;
  double hess_scale;
  double inv_grad_scale;
  double inv_hess_scale;
  bool empty;
};

Scales ComputeScales(Context const* ctx, common::Span<GradientPair const> gpair,
                     int num_grad_quant_bins) {
  Scales s{};
  s.empty = gpair.empty();
  if (s.empty) {
    s.grad_scale = 1.0;
    s.hess_scale = 1.0;
    s.inv_grad_scale = 1.0;
    s.inv_hess_scale = 1.0;
    return s;
  }

  auto beg = thrust::make_transform_iterator(dh::tcbegin(gpair), ToAbsMax{});
  AbsMaxPair maxima = dh::Reduce(ctx->CUDACtx()->CTP(), beg, beg + gpair.size(), AbsMaxPair{},
                                 cuda::std::plus<AbsMaxPair>{});
  maxima.grad = collective::GlobalMax(ctx, maxima.grad);
  maxima.hess = collective::GlobalMax(ctx, maxima.hess);

  s.max_grad = maxima.grad;
  s.max_hess = maxima.hess;
  if (s.max_grad <= 0.0 && s.max_hess <= 0.0) {
    s.empty = true;
    s.grad_scale = 1.0;
    s.hess_scale = 1.0;
    s.inv_grad_scale = 1.0;
    s.inv_hess_scale = 1.0;
    return s;
  }
  if (s.max_grad <= 0.0) {
    s.max_grad = 1.0;
  }
  if (s.max_hess <= 0.0) {
    s.max_hess = 1.0;
  }
  s.grad_scale = s.max_grad / static_cast<double>(num_grad_quant_bins / 2);
  s.hess_scale = s.max_hess / static_cast<double>(num_grad_quant_bins);
  CHECK_GT(s.grad_scale, 0.0);
  CHECK_GT(s.hess_scale, 0.0);
  s.inv_grad_scale = 1.0 / s.grad_scale;
  s.inv_hess_scale = 1.0 / s.hess_scale;
  return s;
}
}  // namespace

LowBitQuantResult DiscretizeGradientsToInt(Context const* ctx,
                                           common::Span<GradientPair const> gpair_in,
                                           int num_grad_quant_bins, bool stochastic_rounding,
                                           std::uint64_t seed,
                                           linalg::Matrix<GradientPairInt64>* p_out) {
  CHECK_GE(num_grad_quant_bins, 2);
  auto n = gpair_in.size();
  if (p_out->Empty()) {
    *p_out = linalg::Matrix<GradientPairInt64>{{n, static_cast<std::size_t>(1)}, ctx->Device(),
                                               linalg::kF};
  } else {
    p_out->Reshape(n, 1);
  }
  auto out = p_out->View(ctx->Device());
  CHECK(out.FContiguous());

  auto scales = ComputeScales(ctx, gpair_in, num_grad_quant_bins);
  LowBitQuantResult result{scales.grad_scale, scales.hess_scale};
  if (n == 0) {
    return result;
  }

  auto d_in = gpair_in.data();
  auto d_out = out.Values().data();
  bool stochastic = stochastic_rounding;
  double inv_g = scales.inv_grad_scale;
  double inv_h = scales.inv_hess_scale;
  bool empty = scales.empty;

  dh::LaunchN(n, ctx->CUDACtx()->Stream(), [=] XGBOOST_DEVICE(std::size_t i) {
    if (empty) {
      d_out[i] = GradientPairInt64{};
      return;
    }
    auto g = d_in[i];
    float rnd_g = HashToUnitFloat(seed + static_cast<std::uint64_t>(i) * 2u);
    float rnd_h = HashToUnitFloat(seed + static_cast<std::uint64_t>(i) * 2u + 1u);
    auto qg = QuantizeSignedInt(g.GetGrad(), inv_g, rnd_g, stochastic);
    auto qh = QuantizeHessInt(g.GetHess(), inv_h, rnd_h, stochastic);
    // Widen int8 into int64 containers for existing hist atomics (int32-range integers).
    d_out[i] = GradientPairInt64{static_cast<GradientPairInt64::ValueT>(qg),
                                 static_cast<GradientPairInt64::ValueT>(qh)};
  });
  return result;
}

void MakeLowBitQuantiserGroup(Context const* ctx, LowBitQuantResult const& scales,
                              GradientQuantiserGroup* out) {
  *out = GradientQuantiserGroup::FromQuantisers(ctx, {MakeLowBitQuantiser(scales)});
}

void ApplyLowBitGradientQuantization(Context const* ctx, common::Span<GradientPair> gpair,
                                     int num_grad_quant_bins, bool stochastic_rounding,
                                     std::uint64_t seed) {
  CHECK_GE(num_grad_quant_bins, 2);
  if (gpair.empty()) {
    return;
  }
  auto scales = ComputeScales(ctx, gpair, num_grad_quant_bins);
  if (scales.empty) {
    return;
  }
  auto d_gpair = gpair.data();
  auto n = gpair.size();
  bool stochastic = stochastic_rounding;
  double inv_g = scales.inv_grad_scale;
  double inv_h = scales.inv_hess_scale;
  double grad_scale = scales.grad_scale;
  double hess_scale = scales.hess_scale;
  dh::LaunchN(n, ctx->CUDACtx()->Stream(), [=] XGBOOST_DEVICE(std::size_t i) {
    auto g = d_gpair[i];
    float rnd_g = HashToUnitFloat(seed + static_cast<std::uint64_t>(i) * 2u);
    float rnd_h = HashToUnitFloat(seed + static_cast<std::uint64_t>(i) * 2u + 1u);
    auto qg = QuantizeSignedInt(g.GetGrad(), inv_g, rnd_g, stochastic);
    auto qh = QuantizeHessInt(g.GetHess(), inv_h, rnd_h, stochastic);
    d_gpair[i] = GradientPair{static_cast<float>(static_cast<double>(qg) * grad_scale),
                              static_cast<float>(static_cast<double>(qh) * hess_scale)};
  });
}
}  // namespace xgboost::tree
