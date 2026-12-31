/**
 * Copyright 2026, XGBoost Contributors
 * \file multiclass_obj.cu
 * \brief CUDA implementations of multiclass objective kernels.
 */
#include <dmlc/registry.h>

#include <algorithm>  // for min
#include <cmath>      // for expf, fabsf, fmaxf
#include <cstddef>    // for size_t
#include <cstdint>    // for int32_t, int64_t, uint32_t
#include <limits>     // for numeric_limits

#include "../collective/aggregator.h"    // for GlobalSum
#include "../common/device_helpers.cuh"  // for LaunchN, DivRoundUp, safe_cuda
#include "../common/kernel.h"            // for KernelRegistration
#include "../common/linalg_op.cuh"       // for SmallHistogram, vector operations
#include "../common/math.h"              // for FindMaxIndex, Softmax
#include "../common/optional_weight.h"   // for MakeOptionalWeights
#include "../common/stats.h"             // for Mean
#include "../common/transform.h"         // for Transform
#include "elementwise_objective.cuh"     // for CUDA elementwise kernels
#include "multiclass_obj.h"

namespace xgboost::obj {
DMLC_REGISTRY_FILE_TAG(multiclass_kernel_cuda);
namespace {
constexpr std::uint32_t kFullMask = 0xffffffffu;
constexpr int kWarpSize = 32;
constexpr int kBlockThreads = 256;
constexpr int kNumWarps = kBlockThreads / kWarpSize;

template <int kGroupSize>
__device__ __forceinline__ float WarpGroupReduceMax(float val) {
#pragma unroll
  for (int offset = kGroupSize >> 1; offset > 0; offset >>= 1) {
    val = fmaxf(val, __shfl_xor_sync(kFullMask, val, offset, kGroupSize));
  }
  return val;
}

template <int kGroupSize>
__device__ __forceinline__ float WarpGroupReduceSum(float val) {
#pragma unroll
  for (int offset = kGroupSize >> 1; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(kFullMask, val, offset, kGroupSize);
  }
  return val;
}

__device__ __forceinline__ float BlockReduceMax(float val, float* smem) {
  val = WarpGroupReduceMax<kWarpSize>(val);
  int const lane = threadIdx.x & (kWarpSize - 1);
  int const warp_id = threadIdx.x >> 5;
  if (lane == 0) {
    smem[warp_id] = val;
  }
  __syncthreads();
  if (warp_id == 0) {
    float v = lane < kNumWarps ? smem[lane] : std::numeric_limits<float>::lowest();
    v = WarpGroupReduceMax<kNumWarps>(v);
    if (lane == 0) {
      smem[kNumWarps] = v;
    }
  }
  __syncthreads();
  return smem[kNumWarps];
}

__device__ __forceinline__ float BlockReduceSum(float val, float* smem) {
  val = WarpGroupReduceSum<kWarpSize>(val);
  int const lane = threadIdx.x & (kWarpSize - 1);
  int const warp_id = threadIdx.x >> 5;
  if (lane == 0) {
    smem[warp_id] = val;
  }
  __syncthreads();
  if (warp_id == 0) {
    float v = lane < kNumWarps ? smem[lane] : 0.0f;
    v = WarpGroupReduceSum<kNumWarps>(v);
    if (lane == 0) {
      smem[kNumWarps] = v;
    }
  }
  __syncthreads();
  return smem[kNumWarps];
}

// Warp/sub-warp cooperative softmax gradient kernel for n_classes <= 256.
// Performs a single coalesced read pass over predictions, caches expf(x - max) in registers,
// and writes coalesced GradientPair outputs with zero shared memory and zero FP64 promotion.
template <int kGroupSize, int kItemsPerThread>
__global__ void MulticlassGradientWarpKernel(float const* __restrict__ preds,
                                             linalg::TensorView<float const, 2> labels,
                                             common::OptionalWeights weights,
                                             GradientPair* __restrict__ out_gpair,
                                             std::size_t n_rows, std::int64_t n_classes) {
  constexpr int kGroupsPerBlock = kBlockThreads / kGroupSize;
  std::size_t const row = static_cast<std::size_t>(blockIdx.x) * kGroupsPerBlock +
                          static_cast<std::size_t>(threadIdx.x / kGroupSize);
  int const lane = threadIdx.x & (kGroupSize - 1);
  bool const valid_row = row < n_rows;

  float vals[kItemsPerThread];
  float local_max = std::numeric_limits<float>::lowest();

  if (valid_row) {
    float const* row_preds = preds + row * static_cast<std::size_t>(n_classes);
#pragma unroll
    for (int i = 0; i < kItemsPerThread; ++i) {
      std::int64_t const k =
          static_cast<std::int64_t>(lane) + static_cast<std::int64_t>(i) * kGroupSize;
      if (k < n_classes) {
        float const v = row_preds[k];
        vals[i] = v;
        local_max = fmaxf(local_max, v);
      }
    }
  }

  local_max = WarpGroupReduceMax<kGroupSize>(local_max);

  float local_sum = 0.0f;
  if (valid_row) {
#pragma unroll
    for (int i = 0; i < kItemsPerThread; ++i) {
      std::int64_t const k =
          static_cast<std::int64_t>(lane) + static_cast<std::int64_t>(i) * kGroupSize;
      if (k < n_classes) {
        float const e = expf(vals[i] - local_max);
        vals[i] = e;
        local_sum += e;
      }
    }
  }

  local_sum = WarpGroupReduceSum<kGroupSize>(local_sum);

  if (valid_row) {
    float const inv_wsum = 1.0f / local_sum;
    float const label = labels(row, 0);
    float const weight = weights[row];
    GradientPair* row_gpair = out_gpair + row * static_cast<std::size_t>(n_classes);
#pragma unroll
    for (int i = 0; i < kItemsPerThread; ++i) {
      std::int64_t const k =
          static_cast<std::int64_t>(lane) + static_cast<std::int64_t>(i) * kGroupSize;
      if (k < n_classes) {
        float const probability = vals[i] * inv_wsum;
        float const grad = label == k ? probability - 1.0f : probability;
        // Absolute-residual pseudo-Hessian |p - y|; see the CPU kernel for the rationale.
        float const hess = fmaxf(fabsf(grad) * weight, 1e-16f);
        row_gpair[k] = {grad * weight, hess};
      }
    }
  }
}

// Block-cooperative register-cached softmax gradient kernel for 256 < n_classes <= 2048.
template <int kItemsPerThread>
__global__ void MulticlassGradientBlockRegKernel(float const* __restrict__ preds,
                                                 linalg::TensorView<float const, 2> labels,
                                                 common::OptionalWeights weights,
                                                 GradientPair* __restrict__ out_gpair,
                                                 std::size_t n_rows, std::int64_t n_classes) {
  __shared__ float smem[kNumWarps + 1];
  for (std::size_t row = blockIdx.x; row < n_rows; row += gridDim.x) {
    float const* row_preds = preds + row * static_cast<std::size_t>(n_classes);
    float vals[kItemsPerThread];
    float local_max = std::numeric_limits<float>::lowest();

#pragma unroll
    for (int i = 0; i < kItemsPerThread; ++i) {
      std::int64_t const k =
          static_cast<std::int64_t>(threadIdx.x) + static_cast<std::int64_t>(i) * kBlockThreads;
      if (k < n_classes) {
        float const v = row_preds[k];
        vals[i] = v;
        local_max = fmaxf(local_max, v);
      }
    }

    float const row_max = BlockReduceMax(local_max, smem);

    float local_sum = 0.0f;
#pragma unroll
    for (int i = 0; i < kItemsPerThread; ++i) {
      std::int64_t const k =
          static_cast<std::int64_t>(threadIdx.x) + static_cast<std::int64_t>(i) * kBlockThreads;
      if (k < n_classes) {
        float const e = expf(vals[i] - row_max);
        vals[i] = e;
        local_sum += e;
      }
    }

    float const inv_wsum = 1.0f / BlockReduceSum(local_sum, smem);
    float const label = labels(row, 0);
    float const weight = weights[row];
    GradientPair* row_gpair = out_gpair + row * static_cast<std::size_t>(n_classes);
#pragma unroll
    for (int i = 0; i < kItemsPerThread; ++i) {
      std::int64_t const k =
          static_cast<std::int64_t>(threadIdx.x) + static_cast<std::int64_t>(i) * kBlockThreads;
      if (k < n_classes) {
        float const probability = vals[i] * inv_wsum;
        float const grad = label == k ? probability - 1.0f : probability;
        float const hess = fmaxf(fabsf(grad) * weight, 1e-16f);
        row_gpair[k] = {grad * weight, hess};
      }
    }
  }
}

// Block-cooperative coalesced fallback kernel for arbitrarily large n_classes > 2048.
__global__ void MulticlassGradientBlockLargeKernel(float const* __restrict__ preds,
                                                   linalg::TensorView<float const, 2> labels,
                                                   common::OptionalWeights weights,
                                                   GradientPair* __restrict__ out_gpair,
                                                   std::size_t n_rows, std::int64_t n_classes) {
  __shared__ float smem[kNumWarps + 1];
  for (std::size_t row = blockIdx.x; row < n_rows; row += gridDim.x) {
    float const* row_preds = preds + row * static_cast<std::size_t>(n_classes);
    float local_max = std::numeric_limits<float>::lowest();
    for (std::int64_t k = threadIdx.x; k < n_classes; k += kBlockThreads) {
      local_max = fmaxf(local_max, row_preds[k]);
    }
    float const row_max = BlockReduceMax(local_max, smem);

    float local_sum = 0.0f;
    for (std::int64_t k = threadIdx.x; k < n_classes; k += kBlockThreads) {
      local_sum += expf(row_preds[k] - row_max);
    }
    float const inv_wsum = 1.0f / BlockReduceSum(local_sum, smem);

    float const label = labels(row, 0);
    float const weight = weights[row];
    GradientPair* row_gpair = out_gpair + row * static_cast<std::size_t>(n_classes);
    for (std::int64_t k = threadIdx.x; k < n_classes; k += kBlockThreads) {
      float const probability = expf(row_preds[k] - row_max) * inv_wsum;
      float const grad = label == k ? probability - 1.0f : probability;
      float const hess = fmaxf(fabsf(grad) * weight, 1e-16f);
      row_gpair[k] = {grad * weight, hess};
    }
  }
}

template <int kGroupSize, int kItemsPerThread>
void LaunchMulticlassGradientWarp(cudaStream_t stream, float const* preds,
                                  linalg::TensorView<float const, 2> labels,
                                  common::OptionalWeights weights, GradientPair* out_gpair,
                                  std::size_t n_rows, std::int64_t n_classes) {
  constexpr std::size_t kGroupsPerBlock = kBlockThreads / kGroupSize;
  auto const grid = static_cast<std::uint32_t>(common::DivRoundUp(n_rows, kGroupsPerBlock));
  MulticlassGradientWarpKernel<kGroupSize, kItemsPerThread>
      <<<grid, kBlockThreads, 0, stream>>>(preds, labels, weights, out_gpair, n_rows, n_classes);
}

void MulticlassGradientCuda(Context const* ctx, HostDeviceVector<float> const& preds,
                            MetaInfo const& info, std::int64_t n_classes,
                            linalg::Matrix<GradientPair>* out_gpair) {
  auto device = ctx->Device();
  CHECK(device.IsCUDA());
  preds.SetDevice(device);
  auto predt = linalg::MakeTensorView(ctx, &preds, info.num_row_, n_classes);
  auto labels = info.labels.View(device);
  auto weights = common::MakeOptionalWeights(device, info.weights_);
  out_gpair->SetDevice(device);
  out_gpair->Reshape(info.num_row_, n_classes);
  auto gpair = out_gpair->View(device);

  if (info.num_row_ == 0 || n_classes <= 0) {
    return;
  }

  auto stream = ctx->CUDACtx()->Stream();
  float const* pred_ptr = predt.Values().data();
  GradientPair* gpair_ptr = gpair.Values().data();
  std::size_t const n_rows = info.num_row_;

  if (n_classes <= 2) {
    LaunchMulticlassGradientWarp<2, 1>(stream, pred_ptr, labels, weights, gpair_ptr, n_rows,
                                       n_classes);
  } else if (n_classes <= 4) {
    LaunchMulticlassGradientWarp<4, 1>(stream, pred_ptr, labels, weights, gpair_ptr, n_rows,
                                       n_classes);
  } else if (n_classes <= 8) {
    LaunchMulticlassGradientWarp<8, 1>(stream, pred_ptr, labels, weights, gpair_ptr, n_rows,
                                       n_classes);
  } else if (n_classes <= 16) {
    LaunchMulticlassGradientWarp<16, 1>(stream, pred_ptr, labels, weights, gpair_ptr, n_rows,
                                        n_classes);
  } else if (n_classes <= 32) {
    LaunchMulticlassGradientWarp<32, 1>(stream, pred_ptr, labels, weights, gpair_ptr, n_rows,
                                        n_classes);
  } else if (n_classes <= 64) {
    LaunchMulticlassGradientWarp<32, 2>(stream, pred_ptr, labels, weights, gpair_ptr, n_rows,
                                        n_classes);
  } else if (n_classes <= 128) {
    LaunchMulticlassGradientWarp<32, 4>(stream, pred_ptr, labels, weights, gpair_ptr, n_rows,
                                        n_classes);
  } else if (n_classes <= 256) {
    LaunchMulticlassGradientWarp<32, 8>(stream, pred_ptr, labels, weights, gpair_ptr, n_rows,
                                        n_classes);
  } else {
    auto const grid = static_cast<std::uint32_t>(std::min<std::size_t>(n_rows, 2147483647ULL));
    if (n_classes <= 512) {
      MulticlassGradientBlockRegKernel<2><<<grid, kBlockThreads, 0, stream>>>(
          pred_ptr, labels, weights, gpair_ptr, n_rows, n_classes);
    } else if (n_classes <= 1024) {
      MulticlassGradientBlockRegKernel<4><<<grid, kBlockThreads, 0, stream>>>(
          pred_ptr, labels, weights, gpair_ptr, n_rows, n_classes);
    } else if (n_classes <= 2048) {
      MulticlassGradientBlockRegKernel<8><<<grid, kBlockThreads, 0, stream>>>(
          pred_ptr, labels, weights, gpair_ptr, n_rows, n_classes);
    } else {
      MulticlassGradientBlockLargeKernel<<<grid, kBlockThreads, 0, stream>>>(
          pred_ptr, labels, weights, gpair_ptr, n_rows, n_classes);
    }
  }
  dh::safe_cuda(cudaGetLastError());
}

void MulticlassTransformCuda(Context const* ctx, HostDeviceVector<float>* predictions,
                             std::int32_t n_classes, bool probability) {
  auto device = ctx->Device();
  CHECK(device.IsCUDA());
  auto n_samples = predictions->Size() / n_classes;
  if (probability) {
    common::Transform<>::Init(
        [=] XGBOOST_DEVICE(std::size_t row, common::Span<float> values) {
          auto point = values.subspan(row * n_classes, n_classes);
          common::Softmax(point.begin(), point.end());
        },
        common::Range{0, static_cast<std::int64_t>(n_samples)}, ctx->Threads(), device)
        .Eval(predictions);
  } else {
    HostDeviceVector<float> output(n_samples, 0.0f, device);
    common::Transform<>::Init(
        [=] XGBOOST_DEVICE(std::size_t row, common::Span<float const> values,
                           common::Span<float> output) {
          auto point = values.subspan(row * n_classes, n_classes);
          output[row] = common::FindMaxIndex(point.cbegin(), point.cend()) - point.cbegin();
        },
        common::Range{0, static_cast<std::int64_t>(n_samples)}, ctx->Threads(), device)
        .Eval(predictions, &output);
    predictions->Resize(output.Size());
    predictions->Copy(output);
  }
}

void MulticlassInitEstimationCuda(Context const* ctx, MetaInfo const& info, std::int64_t n_classes,
                                  linalg::Vector<float>* base_score) {
  auto device = ctx->Device();
  CHECK(device.IsCUDA());
  *base_score = linalg::Zeros<float>(ctx, n_classes);
  auto labels = info.labels.View(device);
  auto weights = common::MakeOptionalWeights(device, info.weights_);
  auto intercept = base_score->View(device);
  linalg::SmallHistogram(ctx, labels, weights, intercept);
  auto sum_weight = common::SumOptionalWeights(ctx, weights, info.labels.Size());
  collective::SafeColl(collective::GlobalSum(ctx, intercept, &sum_weight));
  CHECK_GE(sum_weight, kRtEps);
  linalg::VecScaDiv(ctx, intercept, sum_weight);
  linalg::LogE(ctx, intercept, kRtEps);
  linalg::Vector<float> mean;
  common::Mean(ctx, intercept, &mean);
  auto mean_d = mean.View(device);
  dh::LaunchN(intercept.Size(), ctx->CUDACtx()->Stream(),
              [=] XGBOOST_DEVICE(std::size_t i) mutable { intercept(i) -= mean_d(0); });
}

auto const kRegisterMulticlassGradientCuda =
    common::KernelRegistration<MulticlassGradientKernel>{DeviceOrd::kCUDA, &MulticlassGradientCuda};
auto const kRegisterMulticlassInitEstimationCuda =
    common::KernelRegistration<MulticlassInitEstimationKernel>{DeviceOrd::kCUDA,
                                                               &MulticlassInitEstimationCuda};
auto const kRegisterMulticlassTransformCuda = common::KernelRegistration<MulticlassTransformKernel>{
    DeviceOrd::kCUDA, &MulticlassTransformCuda};
auto const kRegisterMulticlassValidationCuda =
    elementwise::RegisterValidationCuda<MulticlassLabelCheck>();
auto const kRegisterMulticlassCenterCuda = elementwise::RegisterTransformCuda<MulticlassCenter>();
}  // namespace
}  // namespace xgboost::obj
