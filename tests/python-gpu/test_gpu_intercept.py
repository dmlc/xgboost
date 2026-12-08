from itertools import product

import pytest

from xgboost.testing.intercept import (
    run_adaptive,
    run_exp_family,
    run_init_estimation,
    run_large_intercept,
    run_logistic_degenerate,
    run_tweedie_degenerate,
)


def test_init_estimation() -> None:
    run_init_estimation("hist", "cuda")


@pytest.mark.parametrize(
    "tree_method,weighted", list(product(["approx", "hist"], [True, False]))
)
def test_adaptive(tree_method: str, weighted: bool) -> None:
    run_adaptive(tree_method, weighted, "cuda")


def test_exp_family() -> None:
    run_exp_family("cuda")


def test_logistic_degenerate() -> None:
    run_logistic_degenerate("cuda")


def test_tweedie_degenerate() -> None:
    run_tweedie_degenerate("cuda")


@pytest.mark.parametrize("tree_method", ["approx", "hist"])
def test_large_intercept(tree_method: str) -> None:
    run_large_intercept(tree_method, "cuda")
