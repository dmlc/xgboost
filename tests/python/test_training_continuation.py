from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest
from hypothesis import given, settings

import xgboost as xgb
from xgboost import testing as tm
from xgboost.testing.continuation import (
    make_determinism_strategy,
    run_training_continuation_determinism,
    run_training_continuation_model_output,
)


class TestTrainingContinuation:
    num_parallel_tree = 3

    def generate_parameters(self) -> List[Dict[str, Any]]:
        xgb_params_01_binary = {
            "nthread": 1,
        }

        xgb_params_02_binary = {
            "nthread": 1,
            "num_parallel_tree": self.num_parallel_tree,
        }

        xgb_params_03_binary = {
            "nthread": 1,
            "num_class": 5,
            "num_parallel_tree": self.num_parallel_tree,
        }

        return [xgb_params_01_binary, xgb_params_02_binary, xgb_params_03_binary]

    def run_training_continuation(
        self,
        xgb_params_01: Dict[str, Any],
        xgb_params_02: Dict[str, Any],
        xgb_params_03: Dict[str, Any],
        tmp_path: Path,
    ) -> None:
        from sklearn.datasets import load_digits
        from sklearn.metrics import mean_squared_error

        digits_2class = load_digits(n_class=2)
        digits_5class = load_digits(n_class=5)

        X_2class = digits_2class["data"]
        y_2class = digits_2class["target"]

        X_5class = digits_5class["data"]
        y_5class = digits_5class["target"]

        dtrain_2class = xgb.DMatrix(X_2class, label=y_2class)
        dtrain_5class = xgb.DMatrix(X_5class, label=y_5class)

        gbdt_01 = xgb.train(xgb_params_01, dtrain_2class, num_boost_round=10)
        ntrees_01 = len(gbdt_01.get_dump())
        assert ntrees_01 == 10

        model_path = tmp_path / "xgb_tc.json"
        gbdt_02 = xgb.train(xgb_params_01, dtrain_2class, num_boost_round=0)
        gbdt_02.save_model(model_path)

        gbdt_02a = xgb.train(
            xgb_params_01, dtrain_2class, num_boost_round=10, xgb_model=gbdt_02
        )
        gbdt_02b = xgb.train(
            xgb_params_01, dtrain_2class, num_boost_round=10, xgb_model=model_path
        )
        ntrees_02a = len(gbdt_02a.get_dump())
        ntrees_02b = len(gbdt_02b.get_dump())
        assert ntrees_02a == 10
        assert ntrees_02b == 10

        res1 = mean_squared_error(y_2class, gbdt_01.predict(dtrain_2class))
        res2 = mean_squared_error(y_2class, gbdt_02a.predict(dtrain_2class))
        assert res1 == res2

        res1 = mean_squared_error(y_2class, gbdt_01.predict(dtrain_2class))
        res2 = mean_squared_error(y_2class, gbdt_02b.predict(dtrain_2class))
        assert res1 == res2

        gbdt_03 = xgb.train(xgb_params_01, dtrain_2class, num_boost_round=3)
        gbdt_03.save_model(model_path)

        gbdt_03a = xgb.train(
            xgb_params_01, dtrain_2class, num_boost_round=7, xgb_model=gbdt_03
        )
        gbdt_03b = xgb.train(
            xgb_params_01, dtrain_2class, num_boost_round=7, xgb_model=model_path
        )
        ntrees_03a = len(gbdt_03a.get_dump())
        ntrees_03b = len(gbdt_03b.get_dump())
        assert ntrees_03a == 10
        assert ntrees_03b == 10

        res1 = mean_squared_error(y_2class, gbdt_03a.predict(dtrain_2class))
        res2 = mean_squared_error(y_2class, gbdt_03b.predict(dtrain_2class))
        assert res1 == res2

        gbdt_04 = xgb.train(xgb_params_02, dtrain_2class, num_boost_round=3)
        res1 = mean_squared_error(y_2class, gbdt_04.predict(dtrain_2class))
        res2 = mean_squared_error(
            y_2class,
            gbdt_04.predict(
                dtrain_2class, iteration_range=(0, gbdt_04.num_boosted_rounds())
            ),
        )
        assert res1 == res2

        gbdt_04 = xgb.train(
            xgb_params_02, dtrain_2class, num_boost_round=7, xgb_model=gbdt_04
        )
        res1 = mean_squared_error(y_2class, gbdt_04.predict(dtrain_2class))
        res2 = mean_squared_error(
            y_2class,
            gbdt_04.predict(
                dtrain_2class, iteration_range=(0, gbdt_04.num_boosted_rounds())
            ),
        )
        assert res1 == res2

        gbdt_05 = xgb.train(xgb_params_03, dtrain_5class, num_boost_round=7)
        gbdt_05 = xgb.train(
            xgb_params_03, dtrain_5class, num_boost_round=3, xgb_model=gbdt_05
        )

        res1 = gbdt_05.predict(dtrain_5class)
        res2 = gbdt_05.predict(
            dtrain_5class, iteration_range=(0, gbdt_05.num_boosted_rounds())
        )
        np.testing.assert_almost_equal(res1, res2)

    @pytest.mark.skipif(**tm.no_sklearn())
    def test_training_continuation_json(self, tmp_path: Path) -> None:
        params = self.generate_parameters()
        self.run_training_continuation(params[0], params[1], params[2], tmp_path)

    @pytest.mark.skipif(**tm.no_sklearn())
    def test_training_continuation_updaters_json(self, tmp_path: Path) -> None:
        # Picked up from R tests.
        updaters = "grow_colmaker,prune,refresh"
        params = self.generate_parameters()
        for p in params:
            p["updater"] = updaters
        self.run_training_continuation(params[0], params[1], params[2], tmp_path)

    @pytest.mark.skipif(**tm.no_sklearn())
    def test_changed_parameter(self, tmp_path: Path) -> None:
        from sklearn.datasets import load_breast_cancer

        X, y = load_breast_cancer(return_X_y=True)
        clf = xgb.XGBClassifier(n_estimators=2, eval_metric="logloss")
        clf.fit(X, y, eval_set=[(X, y)])
        assert tm.non_increasing(clf.evals_result()["validation_0"]["logloss"])

        clf.save_model(tmp_path / "clf.json")
        loaded = xgb.XGBClassifier()
        loaded.load_model(tmp_path / "clf.json")

        clf = xgb.XGBClassifier(n_estimators=2)
        # change metric to error
        clf.set_params(eval_metric="error")
        clf.fit(X, y, eval_set=[(X, y)], xgb_model=loaded)
        assert tm.non_increasing(clf.evals_result()["validation_0"]["error"])

    @pytest.mark.skipif(**tm.no_sklearn())
    def test_best_iteration(self) -> None:
        from sklearn.datasets import make_regression

        X, y = make_regression(n_samples=256, n_features=4, noise=20.0, random_state=0)
        X_train, y_train, X_valid, y_valid = X[:128], y[:128], X[128:], y[128:]

        stopped = xgb.XGBRegressor(n_estimators=100, early_stopping_rounds=2)
        stopped.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], verbose=False)
        best_iteration = stopped.best_iteration
        n_rounds = stopped.get_booster().num_boosted_rounds()
        assert best_iteration + 1 < n_rounds

        # Without early stopping, prediction uses all trees, including the new ones.
        reg = xgb.XGBRegressor(n_estimators=10)
        reg.fit(X_valid, y_valid, xgb_model=stopped)
        booster = reg.get_booster()
        assert booster.num_boosted_rounds() == n_rounds + 10
        assert booster.attr("best_iteration") is None
        assert booster.attr("best_score") is None
        np.testing.assert_allclose(
            reg.predict(X_valid), booster.predict(xgb.DMatrix(X_valid)), rtol=1e-5
        )
        # The input model is not changed.
        assert stopped.best_iteration == best_iteration

        # The best iteration is still valid if there's no new tree.
        Xy = xgb.DMatrix(X_valid, y_valid)
        refresh = {"process_type": "update", "updater": "refresh"}
        for params, rounds in (({}, 0), (refresh, n_rounds)):
            booster = xgb.train(params, Xy, rounds, xgb_model=stopped.get_booster())
            assert booster.num_boosted_rounds() == n_rounds
            assert booster.best_iteration == best_iteration

        # Early stopping in the second run defines a new best iteration.
        reg = xgb.XGBRegressor(n_estimators=10, early_stopping_rounds=2)
        reg.fit(X, y, eval_set=[(X, y)], xgb_model=stopped, verbose=False)
        assert reg.best_iteration >= n_rounds

    @pytest.mark.parametrize("tree_method", ["hist", "approx", "exact"])
    def test_model_output(self, tree_method: str) -> None:
        run_training_continuation_model_output("cpu", tree_method)


@given(make_determinism_strategy(["hist", "approx", "exact"]))
@settings(deadline=None, print_blob=True, max_examples=10)
@pytest.mark.skipif(**tm.no_sklearn())
def test_continuation_determinism(kwargs: Any) -> None:
    run_training_continuation_determinism(device="cpu", **kwargs)
