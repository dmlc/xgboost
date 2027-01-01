/**
 * Copyright 2020-2026, XGBoost Contributors
 */
#pragma once
#include <type_traits>  // for is_trivially_copyable_v
#include <vector>       // for vector

#include "../../common/deterministic.cuh"   // for PreservePositiveMass
#include "../../common/device_helpers.cuh"  // for ToSpan
#include "../../common/device_vector.cuh"   // for device_vector, DeviceUVector
#include "xgboost/base.h"                   // for GradientPairPrecise, GradientPairInt64
#include "xgboost/context.h"                // for Context
#include "xgboost/linalg.h"                 // for VectorView, MatrixView

namespace xgboost::tree {
/**
 * @brief Per-target quantiser for converting gradients between floating-point and
 *        fixed-point representations.
 */
class GradientQuantiser {
 private:
  /* Convert gradient to fixed point representation. */
  GradientPairPrecise to_fixed_point_;
  /* Convert fixed point representation back to floating point. */
  GradientPairPrecise to_floating_point_;

  template <typename GradientPairT>
  [[nodiscard]] XGBOOST_DEVICE GradientPairInt64
  ToFixedPointImpl(GradientPairT const& gpair) const {
    auto grad = static_cast<GradientPairInt64::ValueT>(gpair.GetGrad() * to_fixed_point_.GetGrad());
    auto hess = static_cast<GradientPairInt64::ValueT>(gpair.GetHess() * to_fixed_point_.GetHess());
    // Preserve positive curvature through fixed-point truncation.
    return {grad, common::PreservePositiveMass(gpair.GetHess(), hess)};
  }

 public:
  GradientQuantiser() = default;
  // Used for test
  GradientQuantiser(GradientPairPrecise to_fixed, GradientPairPrecise to_float)
      : to_fixed_point_{to_fixed}, to_floating_point_{to_float} {}
  [[nodiscard]] XGBOOST_DEVICE GradientPairInt64 ToFixedPoint(GradientPair const& gpair) const {
    return this->ToFixedPointImpl(gpair);
  }
  [[nodiscard]] XGBOOST_DEVICE GradientPairInt64
  ToFixedPoint(GradientPairPrecise const& gpair) const {
    return this->ToFixedPointImpl(gpair);
  }
  [[nodiscard]] XGBOOST_DEVICE GradientPairPrecise
  ToFloatingPoint(GradientPairInt64 const& gpair) const {
    auto g = gpair.GetQuantisedGrad() * to_floating_point_.GetGrad();
    auto h = gpair.GetQuantisedHess() * to_floating_point_.GetHess();
    return {g, h};
  }
};

/**
 * @brief Vector gradient sum view over quantised per-target values, for the vector split
 *        evaluator.
 *
 * @tparam kTargets Number of targets if known at compile time. A static count lets the
 *                  single-target evaluation fold the loops over targets.
 */
template <std::size_t kTargets = common::dynamic_extent>
struct QuantizedGradientSum {
  GradientPairInt64 const* values;
  common::Span<GradientQuantiser const, kTargets> roundings;

  [[nodiscard]] XGBOOST_DEVICE std::size_t Size() const {
    if constexpr (kTargets == common::dynamic_extent) {
      return roundings.size();
    } else {
      return kTargets;
    }
  }
  [[nodiscard]] XGBOOST_DEVICE GradientPairPrecise operator()(std::size_t t) const {
    return roundings.data()[t].ToFloatingPoint(values[t]);
  }
};

static_assert(std::is_trivially_copyable_v<QuantizedGradientSum<>>);

/**
 * @brief Unified quantiser group for single-target and multi-target gradient quantisation.
 */
class GradientQuantiserGroup {
 private:
  std::vector<GradientQuantiser> h_quantizers_;
  dh::DeviceUVector<GradientQuantiser> d_quantizers_;

 public:
  /** @brief Construct from a gradient matrix (n_samples x n_targets). */
  GradientQuantiserGroup(Context const* ctx, linalg::MatrixView<GradientPair const> gpair);
  /** @brief Convenience constructor from a vector (single-target). */
  GradientQuantiserGroup(Context const* ctx, linalg::VectorView<GradientPair const> gpair);

  [[nodiscard]] common::Span<GradientQuantiser const> DeviceSpan() const {
    return dh::ToSpan(this->d_quantizers_);
  }
  [[nodiscard]] GradientQuantiser const& operator[](bst_target_t t) const {
    return this->h_quantizers_[t];
  }
  [[nodiscard]] bst_target_t Size() const { return this->h_quantizers_.size(); }
};

void CalcQuantizedGpairs(Context const* ctx, linalg::MatrixView<GradientPair const> gpairs,
                         common::Span<GradientQuantiser const> roundings,
                         linalg::Matrix<GradientPairInt64>* p_out);
}  // namespace xgboost::tree
