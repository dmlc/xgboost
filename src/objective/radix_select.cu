/**
 * Copyright 2026, XGBoost Contributors
 * \file radix_select.cu
 * \brief CUDA implementation of float32 radix selection.
 */
#include <dmlc/registry.h>  // for DMLC_REGISTRY_FILE_TAG

#include <array>    // std::array
#include <cmath>    // frexpf, ldexpf
#include <cstddef>  // std::size_t
#include <cstdint>  // std::uint32_t

#include "../collective/aggregator.h"    // for GlobalSum
#include "../common/cuda_context.cuh"    // for CUDAContext
#include "../common/deterministic.cuh"   // for FloatQuantiser
#include "../common/device_helpers.cuh"  // for LaunchN
#include "../common/kernel.h"            // for KernelRegistration
#include "../common/optional_weight.h"   // for OptionalWeights
#include "radix_select.h"

namespace xgboost::obj {
DMLC_REGISTRY_FILE_TAG(radix_select_kernel_cuda);

namespace {
constexpr std::size_t kRadixBits{8};
constexpr std::size_t kRadixBins{std::size_t{1} << kRadixBits};
constexpr std::size_t kRadixPasses{sizeof(float) * 8 / kRadixBits};

// Return the one-based rank ceil(alpha * total), with rank zero reserved for empty input.
// A double cannot represent all fixed-point totals. Split alpha into a 64-bit fraction
// and a power of two so rounding never moves a quantile across an exact bin boundary.
__device__ std::uint64_t QuantileRank(float alpha, std::uint64_t total) {
  if (total == 0 || alpha == 1.0f) {
    return total;
  }
  // Since total < 2^64, alpha <= 2^-64 always selects the first rank.
  // same as `std::ldexp(1.0f, -std::numeric_limits<std::uint64_t>::digits)`
  constexpr float kFirstRankThreshold{0x1p-64f};
  if (alpha <= kFirstRankThreshold) {
    return 1;
  }
  int exponent;
  auto fraction = static_cast<std::uint64_t>(ldexpf(frexpf(alpha, &exponent), 64));
  // Round up the high half of the product, then divide by 2^(-exponent), rounding up.
  auto rank = __umul64hi(total, fraction) + (total * fraction != 0);
  return ((rank - 1) >> -exponent) + 1;
}

void RadixSelectCuda(Context const* ctx, linalg::Matrix<float> const& values,
                     HostDeviceVector<float> const& weights, HostDeviceVector<float> const& alphas,
                     bst_target_t n_targets, linalg::Vector<float>* out) {
  auto device = ctx->Device();
  CHECK(device.IsCUDA());
  values.SetDevice(device);
  weights.SetDevice(device);
  alphas.SetDevice(device);
  auto d_values = values.View(device);
  auto d_weights = common::OptionalWeights{weights.ConstDeviceSpan()};
  auto d_alphas = alphas.ConstDeviceSpan();
  auto n_rows = values.Shape(0);
  auto n_alphas = alphas.Size();
  auto n_outputs = n_targets;
  *out = linalg::Zeros<float>(ctx, n_outputs);
  if (n_outputs == 0) {
    return;
  }

  // Even empty workers must participate so all histograms use the same fixed-point scale.
  std::array<double, 2> stats{common::SumOptionalWeights(ctx, d_weights, n_rows),
                              static_cast<double>(n_rows)};
  collective::SafeColl(collective::GlobalSum(ctx, linalg::MakeVec(stats.data(), stats.size())));
  common::FloatQuantiser quantiser{stats[0], static_cast<bst_idx_t>(stats[1])};

  linalg::Vector<std::uint32_t> prefixes = linalg::Zeros<std::uint32_t>(ctx, n_outputs);
  auto ranks = linalg::Zeros<std::uint64_t>(ctx, n_outputs);
  auto histogram = linalg::Zeros<std::uint64_t>(ctx, n_outputs * kRadixBins);
  auto d_prefixes = prefixes.View(device);
  auto d_ranks = ranks.View(device);
  auto d_histogram = histogram.View(device);
  auto stream = ctx->CUDACtx()->Stream();

  for (std::size_t pass{0}; pass < kRadixPasses; ++pass) {
    dh::LaunchN(d_histogram.Size(), stream,
                [=] __device__(std::size_t i) mutable { d_histogram(i) = 0; });
    auto shift = 32 - (pass + 1) * kRadixBits;
    auto prefix_mask = pass == 0 ? 0U : 0xffffffffU << (shift + 8);
    // Histogram the next byte of the order-preserving float key for matching prefixes. Atomic
    // updates replace the per-thread histograms used by the CPU implementation.
    dh::LaunchN(n_rows * n_outputs, stream, [=] __device__(std::size_t i) mutable {
      auto output = i / n_rows;
      auto row = i % n_rows;
      auto column = output / n_alphas;
      auto bits = __float_as_uint(d_values(row, column));
      // Complement negatives and flip the sign bit of non-negatives so unsigned key order agrees
      // with numeric float order. This is the device equivalent of ToOrderedKey in the CPU file.
      auto key = bits ^ (bits & 0x80000000U ? 0xffffffffU : 0x80000000U);
      if ((key & prefix_mask) != d_prefixes(output)) {
        return;
      }
      auto bin = (key >> shift) & (kRadixBins - 1);
      auto w = d_weights[row];
      auto mass = static_cast<std::uint64_t>(quantiser.ToFixedPoint(w));
      // Preserve the support of positive weights for the minimum and maximum quantiles.
      if (w > 0.0f && mass == 0) {
        mass = 1;
      }
      atomicAdd(&d_histogram(output * kRadixBins + bin), mass);
    });
    // All workers must choose the same prefix, so select from the globally summed histogram.
    collective::SafeColl(collective::GlobalSum(ctx, d_histogram));

    dh::LaunchN(n_outputs, stream, [=] __device__(std::size_t output) mutable {
      auto bins = d_histogram.Slice(linalg::Range(output * kRadixBins, (output + 1) * kRadixBins));
      if (pass == 0) {
        std::uint64_t total{0};
        for (std::size_t bin{0}; bin < kRadixBins; ++bin) {
          total += bins(bin);
        }
        d_ranks(output) = QuantileRank(d_alphas[output % n_alphas], total);
      }
      auto rank = d_ranks(output);
      if (rank == 0) {
        return;
      }
      // The rank is relative to the current prefix. Skip the mass of preceding bins.
      for (std::size_t bin{0}; bin < kRadixBins; ++bin) {
        if (rank <= bins(bin)) {
          d_ranks(output) = rank;
          d_prefixes(output) |= static_cast<std::uint32_t>(bin) << shift;
          break;
        }
        rank -= bins(bin);
      }
    });
  }

  // Reverse the ordered-key transform after all four prefix bytes have been selected.
  auto d_out = out->View(device);
  dh::LaunchN(n_outputs, stream, [=] __device__(std::size_t output) mutable {
    auto key = d_prefixes(output);
    auto bits = key ^ (key & 0x80000000U ? 0x80000000U : 0xffffffffU);
    d_out(output) = d_ranks(output) == 0 ? 0.0f : __uint_as_float(bits);
  });
}

auto const kRegisterRadixSelectCuda =
    common::KernelRegistration<RadixSelectKernel>{DeviceOrd::kCUDA, &RadixSelectCuda};
}  // namespace
}  // namespace xgboost::obj
