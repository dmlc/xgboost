import multiprocessing
from concurrent.futures import Future, ThreadPoolExecutor
from typing import List

import numpy as np
import pytest

import xgboost as xgb


@pytest.mark.parametrize("verbosity_level", [0, 1, 2, 3])
def test_global_config_verbosity(verbosity_level: int) -> None:
    def get_current_verbosity() -> int:
        return xgb.get_config()["verbosity"]

    old_verbosity = get_current_verbosity()
    assert old_verbosity == 1
    with xgb.config_context(verbosity=verbosity_level):
        new_verbosity = get_current_verbosity()
        assert new_verbosity == verbosity_level
    assert old_verbosity == get_current_verbosity()


def test_numpy_scalar_verbosity() -> None:
    with xgb.config_context(verbosity=np.int64(2)):
        assert xgb.get_config()["verbosity"] == 2


@pytest.mark.parametrize("use_rmm", [False, True])
def test_global_config_use_rmm(use_rmm: bool) -> None:
    def get_current_use_rmm_flag() -> bool:
        return xgb.get_config()["use_rmm"]

    old_use_rmm_flag = get_current_use_rmm_flag()
    with xgb.config_context(use_rmm=use_rmm):
        new_use_rmm_flag = get_current_use_rmm_flag()
        assert new_use_rmm_flag == use_rmm
    assert old_use_rmm_flag == get_current_use_rmm_flag()


def test_nested_config() -> None:
    verbosity = xgb.get_config()["verbosity"]
    assert verbosity == 1

    with xgb.config_context(verbosity=3):
        assert xgb.get_config()["verbosity"] == 3
        with xgb.config_context(verbosity=2):
            assert xgb.get_config()["verbosity"] == 2
            with xgb.config_context(verbosity=1):
                assert xgb.get_config()["verbosity"] == 1
            assert xgb.get_config()["verbosity"] == 2
        assert xgb.get_config()["verbosity"] == 3

    with xgb.config_context(verbosity=3):
        assert xgb.get_config()["verbosity"] == 3
        with xgb.config_context(verbosity=None):
            assert xgb.get_config()["verbosity"] == 3  # None has no effect

    xgb.set_config(verbosity=2)
    assert xgb.get_config()["verbosity"] == 2
    with xgb.config_context(verbosity=3):
        assert xgb.get_config()["verbosity"] == 3
    xgb.set_config(verbosity=verbosity)  # reset

    verbosity = xgb.get_config()["verbosity"]
    assert verbosity == 1


def test_rejected_config_is_not_applied() -> None:
    config = xgb.get_config()

    with pytest.raises(xgb.core.XGBoostError, match="verbosity"):
        xgb.set_config(verbosity=4)
    assert xgb.get_config() == config

    with pytest.raises(xgb.core.XGBoostError, match="foo"):
        with xgb.config_context(verbosity=0, foo=1):
            pass
    assert xgb.get_config() == config


def test_thread_safety() -> None:
    n_threads = multiprocessing.cpu_count()
    futures: List[Future[None]] = []
    with ThreadPoolExecutor(max_workers=n_threads) as executor:
        for i in range(256):
            f = executor.submit(test_nested_config)
            futures.append(f)

    for f in futures:
        f.result()


def test_nthread() -> None:
    config = xgb.get_config()
    assert config["nthread"] == 0
