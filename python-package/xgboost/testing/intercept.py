"""Tests for estimating the intercept."""

import json
from typing import Dict, List, Optional

import numpy as np
from scipy.special import softmax
from sklearn.datasets import (
    make_classification,
    make_multilabel_classification,
    make_regression,
)

from ..core import Booster, DMatrix, QuantileDMatrix
from ..sklearn import XGBClassifier, XGBRegressor
from ..training import train
from .updater import get_basescore
from .utils import Device, non_increasing


# pylint: disable=too-many-statements
def run_init_estimation(tree_method: str, device: Device) -> None:
    """Test for init estimation."""

    def run_reg(X: np.ndarray, y: np.ndarray) -> None:  # pylint: disable=invalid-name
        reg = XGBRegressor(
            tree_method=tree_method, max_depth=1, n_estimators=1, device=device
        )
        reg.fit(X, y, eval_set=[(X, y)])
        base_score_0 = get_basescore(reg)
        score_0 = reg.evals_result()["validation_0"]["rmse"][0]

        n_targets = 1 if y.ndim == 1 else y.shape[1]
        intercept = np.full(shape=(n_targets,), fill_value=0.5, dtype=np.float32)
        reg = XGBRegressor(
            tree_method=tree_method,
            device=device,
            max_depth=1,
            n_estimators=1,
            base_score=intercept,
        )
        reg.fit(X, y, eval_set=[(X, y)])
        base_score_1 = get_basescore(reg)
        score_1 = reg.evals_result()["validation_0"]["rmse"][0]
        assert not np.isclose(base_score_0, base_score_1).any()
        assert score_0 < score_1  # should be better

    # pylint: disable=unbalanced-tuple-unpacking
    X, y = make_regression(n_samples=4096, random_state=17)
    run_reg(X, y)
    # pylint: disable=unbalanced-tuple-unpacking
    X, y = make_regression(n_samples=4096, n_targets=3, random_state=17)
    run_reg(X, y)

    # pylint: disable=invalid-name
    def run_clf(
        X: np.ndarray, y: np.ndarray, w: Optional[np.ndarray] = None
    ) -> List[float]:
        clf = XGBClassifier(
            tree_method=tree_method, max_depth=1, n_estimators=1, device=device
        )
        if w is not None:
            clf.fit(
                X, y, sample_weight=w, eval_set=[(X, y)], sample_weight_eval_set=[w]
            )
        else:
            clf.fit(X, y, eval_set=[(X, y)])
        base_score_0 = get_basescore(clf)
        if clf.n_classes_ == 2:
            score_0 = clf.evals_result()["validation_0"]["logloss"][0]
        else:
            score_0 = clf.evals_result()["validation_0"]["mlogloss"][0]

        n_targets = 1 if y.ndim == 1 else y.shape[1]
        intercept = np.full(shape=(n_targets,), fill_value=0.5, dtype=np.float32)
        clf = XGBClassifier(
            tree_method=tree_method,
            max_depth=1,
            n_estimators=1,
            device=device,
            base_score=intercept,
        )
        if w is not None:
            clf.fit(
                X, y, sample_weight=w, eval_set=[(X, y)], sample_weight_eval_set=[w]
            )
        else:
            clf.fit(X, y, eval_set=[(X, y)])
        base_score_1 = get_basescore(clf)
        if clf.n_classes_ == 2:
            score_1 = clf.evals_result()["validation_0"]["logloss"][0]
        else:
            score_1 = clf.evals_result()["validation_0"]["mlogloss"][0]
        assert not np.isclose(base_score_0, base_score_1).any()
        assert score_0 < score_1 + 1e-4  # should be better

        return base_score_0

    # pylint: disable=unbalanced-tuple-unpacking
    X, y = make_classification(n_samples=4096, random_state=17)
    run_clf(X, y)
    X, y = make_multilabel_classification(
        n_samples=4096, n_labels=3, n_classes=5, random_state=17
    )
    run_clf(X, y)

    # Extra tests for the classifier.
    X, y = make_classification(
        n_samples=4096, random_state=17, n_classes=5, n_informative=20, n_redundant=0
    )
    intercept = run_clf(X, y)
    # un-transformed intercept sums to 0, as a convention.
    np.testing.assert_allclose(np.sum(softmax(intercept)), 1.0)
    np.testing.assert_allclose(np.sum(intercept), 0.0, atol=1e-6)

    assert np.all(softmax(intercept) > 0)
    np_int = (
        np.histogram(
            y, bins=np.concatenate([np.unique(y), np.array([np.finfo(np.float32).max])])
        )[0]
        / y.shape[0]
    )
    np.testing.assert_allclose(softmax(intercept), np_int, rtol=1e-6)

    rng = np.random.default_rng(1994)
    w = rng.uniform(low=0, high=1, size=(y.shape[0],))
    intercept = run_clf(X, y, w)
    np.testing.assert_allclose(np.sum(softmax(intercept)), 1.0)
    assert np.all(softmax(intercept) > 0)


# pylint: disable=too-many-locals
def run_adaptive(tree_method: str, weighted: bool, device: Device) -> None:
    """Test for adaptive trees."""
    rng = np.random.RandomState(1994)
    n_samples = 256
    X, y = make_regression(  # pylint: disable=unbalanced-tuple-unpacking
        n_samples, 16, random_state=rng
    )
    if weighted:
        w = rng.normal(size=n_samples)
        w -= w.min()
        Xy = DMatrix(X, y, weight=w)

    else:
        Xy = DMatrix(X, y)
        w = np.ones_like(y)

    # DMatrix stores labels and weights as float32. Match the objective's
    # step-function quantile: take the first label that reaches half the weight.
    labels = y.astype(np.float32)
    weights = w.astype(np.float32)
    order = np.argsort(labels)
    labels = labels[order]
    cumulative_weight = np.cumsum(weights[order], dtype=np.float64)
    median_idx = np.searchsorted(
        cumulative_weight, cumulative_weight[-1] / 2.0, side="left"
    )
    base_score = labels[median_idx]

    # Check the base score is expected.
    booster_0 = train(
        {
            "tree_method": tree_method,
            "base_score": base_score,
            "objective": "reg:absoluteerror",
            "device": device,
        },
        Xy,
        num_boost_round=1,
    )
    booster_1 = train(
        {
            "tree_method": tree_method,
            "objective": "reg:absoluteerror",
            "device": device,
        },
        Xy,
        num_boost_round=1,
    )
    config_0 = json.loads(booster_0.save_config())
    config_1 = json.loads(booster_1.save_config())

    np.testing.assert_allclose(
        get_basescore(config_0), get_basescore(config_1), rtol=1e-6
    )

    # check the base score is correctly serialized.
    raw_booster = booster_1.save_raw(raw_format="ubj")
    booster_2 = Booster(model_file=raw_booster)
    config_2 = json.loads(booster_2.save_config())
    assert get_basescore(config_1) == get_basescore(config_2)

    # check we can override the base score.
    booster_0 = train(
        {
            "tree_method": tree_method,
            "base_score": base_score + 1.0,
            "objective": "reg:absoluteerror",
            "device": device,
        },
        Xy,
        num_boost_round=1,
    )
    config_0 = json.loads(booster_0.save_config())
    np.testing.assert_allclose(
        get_basescore(config_0), np.asarray(get_basescore(config_1)) + 1
    )

    # check we can use subsampling.
    evals_result: Dict[str, Dict[str, list]] = {}
    train(
        {
            "tree_method": tree_method,
            "device": device,
            "objective": "reg:absoluteerror",
            "subsample": 0.8,
            "eta": 1.0,
        },
        Xy,
        num_boost_round=10,
        evals=[(Xy, "Train")],
        evals_result=evals_result,
    )
    mae = evals_result["Train"]["mae"]
    assert mae[-1] < 20.0
    assert non_increasing(mae)


def run_exp_family(device: Device) -> None:
    """Exp family has a closed solution."""
    X, y = make_classification(n_samples=128, n_classes=2, weights=[0.8, 0.2])
    Xy = QuantileDMatrix(X, y)
    clf = train(
        {"objective": "binary:logistic", "device": device}, Xy, num_boost_round=1
    )
    reg = train({"objective": "reg:logistic", "device": device}, Xy, num_boost_round=1)
    clf1 = train(
        {"objective": "binary:logitraw", "device": device}, Xy, num_boost_round=1
    )
    # The base score stored in the booster model is un-transformed
    np.testing.assert_allclose([get_basescore(m) for m in (reg, clf)], y.mean())
    np.testing.assert_allclose(get_basescore(clf1), np.log(y.mean() / (1.0 - y.mean())))

    X, y = make_classification(weights=[0.8, 0.2], random_state=2025)
    clf = train(
        {"objective": "binary:logistic", "scale_pos_weight": 2.0, "device": device},
        QuantileDMatrix(X, y),
        num_boost_round=1,
    )
    score = get_basescore(clf)
    expected = 2.0 * y.mean() / (1.0 - y.mean() + 2.0 * y.mean())
    np.testing.assert_allclose(score, expected, rtol=1e-6)


def run_logistic_degenerate(device: Device) -> None:
    """Test https://github.com/dmlc/xgboost/issues/11499 ."""

    def run(v: float) -> None:
        dtrain = DMatrix(np.asarray([[1.0], [1.0]]), label=[v, v])
        bst = train(
            {"objective": "binary:logistic", "device": device},
            dtrain,
            1,
        )
        intercept = get_basescore(bst)
        assert intercept[0] == v

    run(0.0)
    run(1.0)


def run_tweedie_degenerate(device: Device) -> None:
    """Tweedie regression with all-zero labels, which gives a zero intercept."""
    X = np.random.default_rng(2026).normal(size=(64, 2))
    dtrain = DMatrix(X, label=np.zeros(X.shape[0]))
    bst = train({"objective": "reg:tweedie", "device": device}, dtrain, 4)
    assert get_basescore(bst)[0] == 0.0
    predt = bst.predict(dtrain)
    assert np.isfinite(predt).all()
    np.testing.assert_allclose(predt, 0.0, atol=1e-3)


def run_large_intercept(tree_method: str, device: Device) -> None:
    """Small leaf values should not be lost when the intercept is large."""
    rng = np.random.default_rng(2026)
    X = rng.uniform(size=(1024, 4)).astype(np.float32)
    # Multiples of 0.0625 are exact in float32 after adding the offset.
    y = np.round((10.0 * X[:, 0] + 5.0 * X[:, 1]) * 16.0) / 16.0
    offset = 2.0**20
    params = {
        "tree_method": tree_method,
        "device": device,
        "eta": 0.01,
        "max_depth": 4,
    }

    def rmse(predt: np.ndarray, shift: float) -> float:
        return float(np.sqrt(np.mean((predt.astype(np.float64) - shift - y) ** 2)))

    Xy = DMatrix(X, y)
    centred = rmse(train(params, Xy, num_boost_round=512).predict(Xy), 0.0)

    Xy = DMatrix(X, y + offset)
    margin = np.full(y.shape, fill_value=offset, dtype=np.float32)
    X_inplace = X
    if device == "cuda":
        import cupy as cp  # pylint: disable=import-error

        # Use the GPU implementation of inplace prediction.
        X_inplace = cp.array(X)
    Xy_margin = DMatrix(X, y + offset, base_margin=margin)
    for dtrain in (Xy, Xy_margin):
        booster = train(params, dtrain, num_boost_round=512)
        base_margin = margin if dtrain is Xy_margin else None
        # Cached, not cached, and inplace prediction.
        cached = booster.predict(dtrain)
        fresh = booster.predict(DMatrix(X, base_margin=base_margin))
        inplace = booster.inplace_predict(X_inplace, base_margin=base_margin)
        if hasattr(inplace, "get"):
            inplace = inplace.get()
        assert rmse(cached, offset) < centred + 0.05
        # One unit of float32 spacing at the offset.
        np.testing.assert_allclose(cached, fresh, rtol=0, atol=0.125)
        np.testing.assert_allclose(cached, inplace, rtol=0, atol=0.125)
