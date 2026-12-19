/**
 * Copyright 2026, XGBoost Contributors
 * \file squared_log_obj.cc
 * \brief CPU implementation and registration of the squared-log objective.
 */
#include "squared_log_obj.h"

#include <dmlc/registry.h>

#include <algorithm>  // for all_of, max, min
#include <cmath>      // for expm1
#include <cstddef>    // for size_t
#include <cstdint>    // for int32_t, uint8_t
#include <limits>     // for numeric_limits

#include "../common/kernel.h"   // for DispatchKernel
#include "../common/stats.h"    // for SampleMean, WeightedSampleMean
#include "init_estimation.h"    // for CheckInitInputs
#include "xgboost/json.h"       // for Json, String
#include "xgboost/logging.h"    // for CHECK, LOG
#include "xgboost/objective.h"  // for ObjFunction

namespace xgboost::obj {
DMLC_REGISTRY_FILE_TAG(squared_log_obj);

namespace {
auto const kRegisterSquaredLog1pTransformCpu =
    elementwise::RegisterTransformCpu<SquaredLog1pTransform>();
auto const kRegisterSquaredLog1pPredTransformCpu =
    elementwise::RegisterTransformCpu<SquaredLog1pPredTransform>();
auto const kRegisterSquaredLogGradientCpu = elementwise::RegisterGradientCpu<SquaredLogGradient>();
auto const kRegisterSquaredLog1pGradientCpu =
    elementwise::RegisterGradientCpu<SquaredLog1pGradient>();
auto const kRegisterSquaredLogValidationCpu =
    elementwise::RegisterValidationCpu<SquaredLogLabelCheck>();

enum class SquaredLogLink : std::uint8_t { kIdentity, kLog1p };

template <SquaredLogLink kLink>
class SquaredLogRegression : public ObjFunction {
  void CheckLabels(MetaInfo const& info) const {
    auto valid = common::DispatchKernel<SquaredLogValidationKernel>(ctx_, info.labels,
                                                                    SquaredLogLabelCheck{});
    if (!valid) {
      LOG(FATAL) << SquaredLogError::LabelErrorMsg();
    }
  }

 public:
  std::set<std::string> Configure(Args const&) override { return {}; }
  [[nodiscard]] ObjInfo Task() const override {
    return {ObjInfo::kRegression, kLink == SquaredLogLink::kLog1p};
  }
  [[nodiscard]] bst_target_t Targets(MetaInfo const& info) const override {
    return std::max(static_cast<std::size_t>(1), info.labels.Shape(1));
  }

  void InitEstimation(MetaInfo const& info, linalg::Vector<float>* base_score) const override {
    CheckInitInputs(info);
    this->CheckLabels(info);

    linalg::Matrix<float> transformed_labels;
    transformed_labels.SetDevice(ctx_->Device());
    transformed_labels.Reshape(info.labels.Shape());
    transformed_labels.Data()->Copy(*info.labels.Data());
    common::DispatchKernel<SquaredLog1pTransformKernel>(ctx_, transformed_labels.Data(),
                                                        SquaredLog1pTransform{});

    if (info.weights_.Empty()) {
      common::SampleMean(ctx_, transformed_labels, base_score);
    } else {
      common::WeightedSampleMean(ctx_, transformed_labels, info.weights_, base_score);
    }
    auto intercept = base_score->HostView();
    auto max = static_cast<double>(std::numeric_limits<float>::max());
    for (std::size_t i = 0; i < intercept.Size(); ++i) {
      intercept(i) =
          static_cast<float>(std::min(std::expm1(static_cast<double>(intercept(i))), max));
    }
  }

  void GetGradient(HostDeviceVector<float> const& preds, MetaInfo const& info, std::int32_t iter,
                   linalg::Matrix<GradientPair>* out_gpair) override {
    CheckInitInputs(info);
    CHECK_EQ(info.labels.Size(), preds.Size()) << "Invalid shape of labels.";
    if (iter == 0) {
      this->CheckLabels(info);
      if (!info.weights_.Empty()) {
        CHECK_EQ(info.weights_.Size(), info.num_row_)
            << "Number of weights should be equal to the number of data points.";
      }
    }
    if constexpr (kLink == SquaredLogLink::kLog1p) {
      common::DispatchKernel<SquaredLog1pGradientKernel>(ctx_, preds, info, this->Targets(info),
                                                         SquaredLog1pGradient{}, out_gpair);
    } else {
      common::DispatchKernel<SquaredLogGradientKernel>(ctx_, preds, info, this->Targets(info),
                                                       SquaredLogGradient{}, out_gpair);
    }
  }

  std::vector<bst_ulong> PredTransform(HostDeviceVector<float>* io_preds,
                                       std::vector<bst_ulong> shape) const override {
    if constexpr (kLink == SquaredLogLink::kLog1p) {
      common::DispatchKernel<SquaredLog1pPredTransformKernel>(ctx_, io_preds,
                                                              SquaredLog1pPredTransform{});
    }
    return shape;
  }

  void ProbToMargin(linalg::Vector<float>* base_score) const override {
    if constexpr (kLink == SquaredLogLink::kLog1p) {
      auto intercept = base_score->HostView();
      CHECK(std::all_of(linalg::cbegin(intercept), linalg::cend(intercept), SquaredLogLabelCheck{}))
          << "base_score must be greater than -1 for " << Name() << ".";
      common::DispatchKernel<SquaredLog1pTransformKernel>(ctx_, base_score->Data(),
                                                          SquaredLog1pTransform{});
    }
  }

  [[nodiscard]] const char* DefaultEvalMetric() const override { return "rmsle"; }

  void SaveConfig(Json* p_out) const override {
    auto& out = *p_out;
    out["name"] = String{Name()};
  }
  void LoadConfig(Json const&) override {}

  static char const* Name() {
    return kLink == SquaredLogLink::kLog1p ? "reg:squaredlog1perror" : "reg:squaredlogerror";
  }
};
}  // namespace

using SquaredLogErrorRegression = SquaredLogRegression<SquaredLogLink::kIdentity>;
using SquaredLog1pErrorRegression = SquaredLogRegression<SquaredLogLink::kLog1p>;

XGBOOST_REGISTER_OBJECTIVE(SquaredLogErrorRegression, SquaredLogErrorRegression::Name())
    .describe("Regression with squared log error.")
    .set_body([]() {
      LOG(WARNING) << "`reg:squaredlogerror` is now deprecated in favor of "
                      "`reg:squaredlog1perror`.";
      return new SquaredLogErrorRegression();
    });

XGBOOST_REGISTER_OBJECTIVE(SquaredLog1pErrorRegression, SquaredLog1pErrorRegression::Name())
    .describe("Regression with squared log error and a log1p link.")
    .set_body([]() { return new SquaredLog1pErrorRegression(); });
}  // namespace xgboost::obj
