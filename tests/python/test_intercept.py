import json
from itertools import product

import numpy as np
import pytest

import xgboost as xgb
from xgboost import testing as tm
from xgboost.testing.intercept import (
    run_adaptive,
    run_exp_family,
    run_init_estimation,
    run_logistic_degenerate,
    run_tweedie_degenerate,
)


def test_init_estimation() -> None:
    run_init_estimation("hist", "cpu")


@pytest.mark.parametrize("weighted", [False, True])
def test_expectile_empty_worker(weighted: bool) -> None:
    X = np.arange(4, dtype=np.float32).reshape(-1, 1)
    y = np.array([1.0, 3.0, 5.0, 7.0], dtype=np.float32)
    weights = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32) if weighted else None
    params = {
        "objective": "reg:expectileerror",
        "expectile_alpha": [0.25, 0.75],
        "tree_method": "hist",
        "max_depth": 1,
        "min_child_weight": 0,
        "nthread": 1,
    }
    reference = xgb.DMatrix(X, label=y, weight=weights)
    control = xgb.train(params, reference, num_boost_round=2)
    expected = control.predict(reference)
    config = json.loads(control.save_config())
    expected_base_score = json.loads(
        config["learner"]["learner_model_param"]["base_score"]
    )

    def worker() -> None:
        empty = xgb.collective.get_rank() == 0

        def training_data() -> xgb.DMatrix:
            if empty:
                return xgb.DMatrix(np.empty((0, 1), dtype=np.float32))
            return xgb.DMatrix(X, label=y, weight=weights)

        booster = xgb.train(params, training_data(), num_boost_round=1)
        config = json.loads(booster.save_config())
        base_score = json.loads(config["learner"]["learner_model_param"]["base_score"])
        np.testing.assert_allclose(base_score, expected_base_score)
        # Continue with a fresh label-less matrix on the empty worker.
        booster = xgb.train(
            params, training_data(), num_boost_round=1, xgb_model=booster
        )
        predictions = booster.predict(xgb.DMatrix(X))
        np.testing.assert_allclose(predictions, expected, rtol=1e-6)

    tm.run_with_rabit(2, worker)


@pytest.mark.parametrize("labels", [None, np.ones((4, 2), dtype=np.float32)])
def test_expectile_invalid_label_shape(labels: np.ndarray | None) -> None:
    data = xgb.DMatrix(np.arange(4, dtype=np.float32).reshape(-1, 1), label=labels)
    with pytest.raises(
        xgb.core.XGBoostError, match="Multi-target is not yet supported"
    ):
        xgb.train(
            {"objective": "reg:expectileerror", "expectile_alpha": [0.25, 0.75]},
            data,
            1,
        )


@pytest.mark.parametrize(
    "tree_method,weighted", list(product(["approx", "hist"], [True, False]))
)
def test_adaptive(tree_method: str, weighted: bool) -> None:
    run_adaptive(tree_method, weighted, "cpu")


def test_exp_family() -> None:
    run_exp_family("cpu")


def test_logistic_degenerate() -> None:
    run_logistic_degenerate("cpu")


def test_tweedie_degenerate() -> None:
    run_tweedie_degenerate("cpu")


@pytest.mark.parametrize(
    "objective,base_score",
    [("count:poisson", -1.0), ("survival:cox", 0.0), ("survival:cox", -1.0)],
)
def test_non_positive_base_score(objective: str, base_score: float) -> None:
    # The margin is log(base_score), which used to give NaN predictions.
    X = np.random.default_rng(2026).normal(size=(16, 2))
    dtrain = xgb.DMatrix(X, label=np.arange(1, 17, dtype=np.float32))
    booster = xgb.train({"objective": objective, "base_score": base_score}, dtrain, 2)
    assert np.isfinite(booster.predict(dtrain)).all()
