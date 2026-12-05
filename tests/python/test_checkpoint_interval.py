import pickle
from pathlib import Path

import numpy as np
import pytest

import xgboost as xgb


@pytest.mark.parametrize("interval", [1, 2, 4])
@pytest.mark.parametrize("as_pickle", [False, True])
@pytest.mark.parametrize("starting_rounds", [0, 3])
@pytest.mark.parametrize("checkpoint_count", [1, 2])
def test_checkpoint_interval(
    tmp_path: Path,
    interval: int,
    as_pickle: bool,
    starting_rounds: int,
    checkpoint_count: int,
) -> None:
    rng = np.random.default_rng(0)
    features = rng.normal(size=(32, 3))
    data = xgb.DMatrix(features, label=features[:, 0])
    params = {"tree_method": "hist", "nthread": 1, "max_depth": 2}
    initial = (
        xgb.train(params, data, num_boost_round=starting_rounds)
        if starting_rounds
        else None
    )
    callback = xgb.callback.TrainingCheckPoint(
        directory=tmp_path, interval=interval, as_pickle=as_pickle
    )
    model = xgb.train(
        params,
        data,
        num_boost_round=checkpoint_count * interval,
        xgb_model=initial,
        callbacks=[callback],
    )

    suffix = "pkl" if as_pickle else callback.default_format
    expected_rounds = [
        starting_rounds + n * interval for n in range(1, checkpoint_count + 1)
    ]
    expected_paths = [tmp_path / f"model_{n - 1}.{suffix}" for n in expected_rounds]
    assert sorted(tmp_path.iterdir()) == sorted(expected_paths)
    for path, n_rounds in zip(expected_paths, expected_rounds):
        if as_pickle:
            with path.open("rb") as stream:
                checkpoint = pickle.load(stream)
        else:
            checkpoint = xgb.Booster(model_file=path)
        assert checkpoint.num_boosted_rounds() == n_rounds
        reference = model[:n_rounds].predict(data)
        np.testing.assert_array_equal(checkpoint.predict(data), reference)


@pytest.mark.parametrize("as_pickle", [False, True])
@pytest.mark.parametrize("starting_rounds", [0, 3])
def test_checkpoint_waits_for_interval(
    tmp_path: Path, as_pickle: bool, starting_rounds: int
) -> None:
    features = np.arange(24, dtype=float).reshape(8, 3)
    data = xgb.DMatrix(features, label=features[:, 0])
    params = {"tree_method": "hist", "nthread": 1, "max_depth": 2}
    initial = (
        xgb.train(params, data, num_boost_round=starting_rounds)
        if starting_rounds
        else None
    )
    callback = xgb.callback.TrainingCheckPoint(
        directory=tmp_path, interval=4, as_pickle=as_pickle
    )
    xgb.train(params, data, num_boost_round=3, xgb_model=initial, callbacks=[callback])

    assert not list(tmp_path.iterdir())
