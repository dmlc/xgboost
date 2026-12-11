"""Tests for the CUDA implementation of multi-target."""

# pylint: disable=too-many-positional-arguments,missing-function-docstring
import json
from typing import Any, Callable, Dict, Optional

import numpy as np
import pytest
from hypothesis import given, note, settings, strategies

import xgboost as xgb
from xgboost import build_info, config_context
from xgboost import testing as tm
from xgboost.testing.multi_target import (
    all_reg_objectives,
    check_categorical_mixed,
    run_absolute_error,
    run_column_sampling,
    run_deterministic,
    run_eta,
    run_expectile_loss,
    run_feature_importance_strategy_compare,
    run_gradient_based_sampling_accuracy,
    run_grow_policy,
    run_mixed_strategy,
    run_multi_projection_ratio_gamma,
    run_multi_projection_ratio_leaves,
    run_multiclass,
    run_multilabel,
    run_quantile_loss,
    run_subsample,
    run_with_iter,
)
from xgboost.testing.params import hist_parameter_strategy
from xgboost.testing.updater import check_quantile_loss_rf, train_result
from xgboost.testing.utils import Device


@pytest.mark.skipif(**tm.no_pandas())
def test_categorical_mixed() -> None:
    check_categorical_mixed("cuda")


@pytest.mark.parametrize("learning_rate", [1.0, None])
def test_multiclass(learning_rate: Optional[float]) -> None:
    run_multiclass("cuda", learning_rate)


@pytest.mark.parametrize("learning_rate", [1.0, None])
def test_multilabel(learning_rate: Optional[float]) -> None:
    run_multilabel("cuda", learning_rate)


@pytest.mark.parametrize("weighted", [True, False])
def test_quantile_loss(weighted: bool) -> None:
    run_quantile_loss("cuda", weighted)


def test_projected_leaf_storage_order() -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(512, 8))
    y = X @ rng.normal(size=(8, 4))
    booster = xgb.train(
        {
            "device": "cuda",
            "tree_method": "hist",
            "multi_strategy": "multi_output_tree",
            "multi_projection_ratio": 0.5,
            "grow_policy": "lossguide",
            "max_leaves": 16,
        },
        xgb.DMatrix(X, y),
        num_boost_round=1,
    )
    tree = json.loads(booster.save_raw(raw_format="json"))["learner"][
        "gradient_booster"
    ]["model"]["trees"][0]
    # The right-child field of each leaf indexes its serialized vector of weights.
    slots = [
        r for l, r in zip(tree["left_children"], tree["right_children"]) if l == -1
    ]
    assert len(slots) == 16
    assert slots == list(range(len(slots)))


def test_expectile_loss() -> None:
    run_expectile_loss("cuda")


@pytest.mark.parametrize("multi_strategy", ["multi_output_tree", "one_output_per_tree"])
def test_quantile_loss_rf(multi_strategy: str) -> None:
    check_quantile_loss_rf("cuda", "hist", multi_strategy)
    if multi_strategy == "one_output_per_tree":
        check_quantile_loss_rf("cuda", "approx", multi_strategy)


def test_shap_multi_output_tree() -> None:
    X = np.array(
        [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 1.0], [1.0, 2.0]],
        dtype=np.float32,
    )
    y = np.stack([X[:, 0] + 2 * X[:, 1], -X[:, 0] + 0.5 * X[:, 1]], axis=1)
    Xy = xgb.DMatrix(X, y)

    booster = xgb.train(
        {
            "device": "cuda",
            "tree_method": "hist",
            "max_depth": 2,
            "num_target": 2,
            "multi_strategy": "multi_output_tree",
            "objective": "reg:squarederror",
        },
        Xy,
        num_boost_round=3,
    )

    margin = booster.predict(Xy, output_margin=True, strict_shape=True)
    contribs = booster.predict(Xy, pred_contribs=True, strict_shape=True)
    interactions = booster.predict(Xy, pred_interactions=True, strict_shape=True)

    assert margin.shape == (X.shape[0], y.shape[1])
    assert contribs.shape == (X.shape[0], y.shape[1], X.shape[1] + 1)
    assert interactions.shape == (
        X.shape[0],
        y.shape[1],
        X.shape[1] + 1,
        X.shape[1] + 1,
    )
    np.testing.assert_allclose(contribs.sum(axis=2), margin, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(
        interactions.sum(axis=(2, 3)), margin, rtol=1e-4, atol=1e-4
    )


def test_absolute_error() -> None:
    run_absolute_error("cuda")


@pytest.mark.parametrize(
    "ratio,custom",
    [
        (1 / 6, False),
        (0.5, False),
        (0.5, True),
        (np.nextafter(np.float32(1), np.float32(0)), False),
    ],
)
def test_multi_projection_ratio_leaves(ratio: float, custom: bool) -> None:
    run_multi_projection_ratio_leaves("cuda", ratio, custom)


@pytest.mark.parametrize("sampling_method", ["uniform", "gradient_based"])
@pytest.mark.parametrize("model_format", ["raw", "booster", "pickle"])
def test_deterministic(sampling_method: str, model_format: str) -> None:
    run_deterministic("cuda", sampling_method, model_format)


# Cover bypass, minimum dimension, and rounding across both driver policies.
@pytest.mark.parametrize(
    "ratio,grow_policy",
    [(1.0, "depthwise"), (0.2, "depthwise"), (0.5, "lossguide"), (1.0, "lossguide")],
)
def test_multi_projection_ratio_gamma(ratio: float, grow_policy: str) -> None:
    run_multi_projection_ratio_gamma("cuda", ratio, grow_policy)


def test_with_iter() -> None:
    if build_info().get("USE_RMM", False) is True:
        with config_context(use_rmm=True):
            run_with_iter("cuda")
    else:
        with config_context(use_cuda_async_pool=True):
            run_with_iter("cuda")


def test_eta() -> None:
    run_eta("cuda")


def test_column_sampling() -> None:
    run_column_sampling("cuda")


@pytest.mark.parametrize("grow_policy", ["depthwise", "lossguide"])
def test_grow_policy(grow_policy: str) -> None:
    run_grow_policy("cuda", grow_policy)


@pytest.mark.parametrize("use_dart", [False, True], ids=["gbtree", "dart"])
def test_mixed_strategy(use_dart: bool) -> None:
    run_mixed_strategy("cuda", use_dart)


def test_feature_importance_strategy_compare() -> None:
    run_feature_importance_strategy_compare("cuda")


@given(hist_parameter_strategy, strategies.integers(1, 20), tm.multi_dataset_strategy)
@settings(deadline=None, max_examples=50, print_blob=True)
def test_hist(param: Dict[str, Any], num_rounds: int, dataset: tm.TestDataset) -> None:
    param["tree_method"] = "hist"
    param["device"] = "cuda"
    param = dataset.set_params(param)
    result = train_result(param, dataset.get_dmat(), num_rounds)
    note(str(result))
    assert tm.non_increasing(result["train"][dataset.metric])


@pytest.mark.parametrize("obj_fn", all_reg_objectives())
def test_reg_objective(obj_fn: Callable[[Device], None]) -> None:
    obj_fn("cuda")


@pytest.mark.parametrize("sampling_method", ["uniform", "gradient_based"])
def test_subsample(sampling_method: str) -> None:
    run_subsample("cuda", sampling_method)


def test_gradient_based_sampling_accuracy() -> None:
    run_gradient_based_sampling_accuracy("cuda")
