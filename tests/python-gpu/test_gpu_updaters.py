from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from hypothesis import assume, given, note, settings, strategies

import xgboost as xgb
from xgboost import testing as tm
from xgboost.testing.params import (
    cat_parameter_strategy,
    exact_parameter_strategy,
    hist_cache_strategy,
    hist_parameter_strategy,
)
from xgboost.testing.updater import (
    check_categorical_bitfield_boundaries,
    check_categorical_missing,
    check_categorical_ohe,
    check_get_quantile_cut,
    check_quantile_loss,
    check_scalar_base_weights,
    check_split_gain_extremes,
    run_invalid_category,
    run_max_cat,
    train_result,
)

pytestmark = tm.timeout(30)


class TestGPUUpdaters:
    @pytest.mark.parametrize("strategy", ["one_output_per_tree", "multi_output_tree"])
    def test_split_gain_extremes(self, strategy: str) -> None:
        check_split_gain_extremes("cuda", strategy)

    @pytest.mark.parametrize("tree_method", ["approx", "hist"])
    @pytest.mark.parametrize("categorical", [False, True])
    def test_base_weights(self, tree_method: str, categorical: bool) -> None:
        check_scalar_base_weights(tree_method, "cuda", categorical)

    @given(
        exact_parameter_strategy,
        hist_parameter_strategy,
        hist_cache_strategy,
        strategies.integers(1, 20),
        tm.make_dataset_strategy(),
    )
    @settings(deadline=None, max_examples=50, print_blob=True)
    def test_gpu_hist(
        self,
        param: Dict[str, Any],
        hist_param: Dict[str, Any],
        cache_param: Dict[str, Any],
        num_rounds: int,
        dataset: tm.TestDataset,
    ) -> None:
        param.update({"tree_method": "hist", "device": "cuda"})
        param.update(hist_param)
        param.update(cache_param)
        param = dataset.set_params(param)
        result = train_result(param, dataset.get_dmat(), num_rounds)
        note(str(result))
        assert tm.non_increasing(result["train"][dataset.metric])

    @pytest.mark.parametrize("tree_method", ["approx", "hist"])
    def test_cache_size(self, tree_method: str) -> None:
        from sklearn.datasets import make_regression

        X, y = make_regression(n_samples=4096, n_features=64, random_state=1994)
        Xy = xgb.DMatrix(X, y)
        results = []
        for cache_size in [1, 3, 2048]:
            params: Dict[str, Any] = {"tree_method": tree_method, "device": "cuda"}
            params["max_cached_hist_node"] = cache_size
            evals_result: Dict[str, Dict[str, list]] = {}
            xgb.train(
                params,
                Xy,
                num_boost_round=4,
                evals=[(Xy, "Train")],
                evals_result=evals_result,
            )
            results.append(evals_result["Train"]["rmse"])
        for i in range(1, len(results)):
            np.testing.assert_allclose(results[0], results[i])

    @given(
        exact_parameter_strategy,
        hist_parameter_strategy,
        hist_cache_strategy,
        strategies.integers(1, 20),
        tm.make_dataset_strategy(),
    )
    @settings(deadline=None, print_blob=True)
    def test_gpu_approx(
        self,
        param: Dict[str, Any],
        hist_param: Dict[str, Any],
        cache_param: Dict[str, Any],
        num_rounds: int,
        dataset: tm.TestDataset,
    ) -> None:
        param.update({"tree_method": "approx", "device": "cuda"})
        param.update(hist_param)
        param.update(cache_param)
        param = dataset.set_params(param)
        result = train_result(param, dataset.get_dmat(), num_rounds)
        note(str(result))
        assert tm.non_increasing(result["train"][dataset.metric])

    @given(tm.sparse_datasets_strategy)
    @settings(deadline=None, print_blob=True)
    def test_sparse(self, dataset: tm.TestDataset) -> None:
        param = {"tree_method": "hist", "max_bin": 64}
        hist_result = train_result(param, dataset.get_dmat(), 16)
        note(str(hist_result))
        assert tm.non_increasing(hist_result["train"][dataset.metric])

        param = {"tree_method": "hist", "max_bin": 64, "device": "cuda"}
        gpu_hist_result = train_result(param, dataset.get_dmat(), 16)
        note(str(gpu_hist_result))
        assert tm.non_increasing(gpu_hist_result["train"][dataset.metric])

        np.testing.assert_allclose(
            hist_result["train"]["rmse"], gpu_hist_result["train"]["rmse"], rtol=1e-2
        )

    @given(
        strategies.integers(10, 400),
        strategies.integers(3, 8),
        strategies.integers(1, 2),
        strategies.integers(4, 7),
        strategies.integers(5, 16),
        strategies.sampled_from([("approx", False), ("hist", False), ("hist", True)]),
    )
    @settings(deadline=None, max_examples=20, print_blob=True)
    @pytest.mark.skipif(**tm.no_pandas())
    def test_categorical_ohe(
        self,
        rows: int,
        cols: int,
        rounds: int,
        cats: int,
        max_bin: int,
        config: tuple[str, bool],
    ) -> None:
        tree_method, multi_target = config
        check_categorical_ohe(
            rows=rows,
            cols=cols,
            rounds=rounds,
            cats=cats,
            device="cuda",
            tree_method=tree_method,
            extmem=False,
            multi_target=multi_target,
            max_bin=max_bin,
        )

    @given(
        tm.categorical_dataset_strategy,
        hist_parameter_strategy,
        cat_parameter_strategy,
        strategies.integers(4, 32),
    )
    @settings(deadline=None, max_examples=20, print_blob=True)
    @pytest.mark.skipif(**tm.no_pandas())
    def test_categorical_hist(
        self,
        dataset: tm.TestDataset,
        hist_parameters: Dict[str, Any],
        cat_parameters: Dict[str, Any],
        n_rounds: int,
    ) -> None:
        cat_parameters.update(hist_parameters)
        cat_parameters["tree_method"] = "hist"
        cat_parameters["device"] = "cuda"

        results = train_result(cat_parameters, dataset.get_dmat(), n_rounds)
        tm.non_increasing(results["train"]["rmse"])

    @given(
        tm.categorical_dataset_strategy,
        hist_parameter_strategy,
        cat_parameter_strategy,
        strategies.integers(4, 32),
    )
    @settings(deadline=None, max_examples=20, print_blob=True)
    @pytest.mark.skipif(**tm.no_pandas())
    def test_categorical_approx(
        self,
        dataset: tm.TestDataset,
        hist_parameters: Dict[str, Any],
        cat_parameters: Dict[str, Any],
        n_rounds: int,
    ) -> None:
        cat_parameters.update(hist_parameters)
        cat_parameters["tree_method"] = "approx"
        cat_parameters["device"] = "cuda"

        results = train_result(cat_parameters, dataset.get_dmat(), n_rounds)
        tm.non_increasing(results["train"]["rmse"])

    @given(
        hist_parameter_strategy,
        cat_parameter_strategy,
    )
    @settings(deadline=None, max_examples=10, print_blob=True)
    def test_categorical_ames_housing(
        self,
        hist_parameters: Dict[str, Any],
        cat_parameters: Dict[str, Any],
    ) -> None:
        cat_parameters.update(hist_parameters)
        dataset = tm.TestDataset(
            "ames_housing", tm.data.get_ames_housing, "reg:squarederror", "rmse"
        )
        cat_parameters["tree_method"] = "hist"
        cat_parameters["device"] = "cuda"
        results = train_result(cat_parameters, dataset.get_dmat(), 16)
        tm.non_increasing(results["train"]["rmse"])

    @given(
        strategies.integers(10, 400),
        strategies.integers(3, 8),
        strategies.integers(4, 7),
    )
    @settings(deadline=None, max_examples=20, print_blob=True)
    @pytest.mark.skipif(**tm.no_pandas())
    def test_categorical_missing(self, rows: int, cols: int, cats: int) -> None:
        check_categorical_missing(
            rows, cols, cats, device="cuda", tree_method="approx", extmem=False
        )
        check_categorical_missing(
            rows, cols, cats, device="cuda", tree_method="hist", extmem=False
        )

    @pytest.mark.skipif(**tm.no_pandas())
    @pytest.mark.parametrize("tree_method", ["hist", "approx"])
    def test_max_cat(self, tree_method: str) -> None:
        run_max_cat(tree_method, "cuda")

    @pytest.mark.parametrize("cats", [32, 64])
    @pytest.mark.parametrize("multi_target", [False, True])
    def test_categorical_bitfield_boundaries(
        self, cats: int, multi_target: bool
    ) -> None:
        check_categorical_bitfield_boundaries("cuda", cats, multi_target)

    @pytest.mark.skipif(**tm.no_cupy())
    @pytest.mark.parametrize("tree_method", ["hist", "approx"])
    def test_invalid_category(self, tree_method: str) -> None:
        run_invalid_category(tree_method, "cuda")

    @pytest.mark.skipif(**tm.no_cupy())
    @given(
        hist_parameter_strategy,
        strategies.integers(1, 20),
        tm.make_dataset_strategy(),
    )
    @settings(deadline=None, max_examples=20, print_blob=True)
    def test_gpu_hist_device_dmatrix(
        self, param: dict, num_rounds: int, dataset: tm.TestDataset
    ) -> None:
        # We cannot handle empty dataset yet
        assume(len(dataset.y) > 0)
        param["tree_method"] = "hist"
        param["device"] = "cuda"
        param = dataset.set_params(param)
        result = train_result(
            param,
            dataset.get_device_dmat(max_bin=param.get("max_bin", None)),
            num_rounds,
        )
        note(str(result))
        assert tm.non_increasing(result["train"][dataset.metric], tolerance=1e-3)

    @given(
        hist_parameter_strategy,
        strategies.integers(1, 3),
        tm.make_dataset_strategy(),
    )
    @settings(deadline=None, max_examples=10, print_blob=True)
    def test_external_memory(
        self, param: Dict[str, Any], num_rounds: int, dataset: tm.TestDataset
    ) -> None:
        # We cannot handle empty dataset yet
        assume(len(dataset.y) > 0)

        with xgb.config_context(use_rmm=True):
            param["tree_method"] = "hist"
            param["device"] = "cuda"
            param = dataset.set_params(param)
            m = dataset.get_external_dmat()
            external_result = train_result(param, m, num_rounds)
            del m
            assert tm.non_increasing(external_result["train"][dataset.metric])

    def test_empty_dmatrix_prediction(self) -> None:
        # FIXME(trivialfis): This should be done with all updaters
        kRows = 0
        kCols = 100

        X = np.empty((kRows, kCols))
        y = np.empty((kRows,))

        dtrain = xgb.DMatrix(X, y)

        bst = xgb.train(
            {"verbosity": 2, "tree_method": "hist", "device": "cuda"},
            dtrain,
            verbose_eval=True,
            num_boost_round=6,
            evals=[(dtrain, "Train")],
        )

        kRows = 100
        X_test = np.random.randn(kRows, kCols)

        dtest = xgb.DMatrix(X_test)
        predictions = bst.predict(dtest)
        # non-distributed, 0.0 is returned due to base_score estimation with 0 gradient.
        np.testing.assert_allclose(predictions, 0.0, 1e-6)

    @pytest.mark.mgpu
    @given(tm.make_dataset_strategy(), strategies.integers(0, 10))
    @settings(deadline=None, max_examples=10, print_blob=True)
    def test_specified_gpu_id_gpu_update(
        self, dataset: tm.TestDataset, gpu_id: int
    ) -> None:
        param = {"tree_method": "hist", "device": f"cuda:{gpu_id}"}
        param = dataset.set_params(param)
        result = train_result(param, dataset.get_dmat(), 10)
        assert tm.non_increasing(result["train"][dataset.metric])

    @pytest.mark.parametrize("weighted", [True, False])
    def test_quantile_loss(self, weighted: bool) -> None:
        check_quantile_loss("hist", weighted, "cuda")

    @pytest.mark.skipif(**tm.no_pandas())
    def test_issue8824(self) -> None:
        # column sampling by node crashes because shared pointers go out of scope
        import pandas as pd

        data = pd.DataFrame(np.random.rand(1024, 8))
        data.columns = "x" + data.columns.astype(str)
        features = data.columns
        data["y"] = data.sum(axis=1) < 4
        dtrain = xgb.DMatrix(data[features], label=data["y"])
        model = xgb.train(
            dtrain=dtrain,
            params={
                "max_depth": 5,
                "learning_rate": 0.05,
                "objective": "binary:logistic",
                "tree_method": "hist",
                "device": "cuda",
                "colsample_bytree": 0.5,
                "colsample_bylevel": 0.5,
                "colsample_bynode": 0.5,  # Causes issues
                "reg_alpha": 0.05,
                "reg_lambda": 0.005,
                "seed": 66,
                "subsample": 0.5,
                "gamma": 0.2,
                "eval_metric": "auc",
            },
            num_boost_round=150,
        )

    @pytest.mark.skipif(**tm.no_cudf())
    def test_get_quantile_cut(self) -> None:
        check_get_quantile_cut("hist", "cuda")

    @staticmethod
    def check_refresh(
        model_params: Dict[str, Any],
        dtrain: xgb.DMatrix,
        dnew: xgb.DMatrix,
        refresh_leaf: bool,
        rounds: int = 4,
    ) -> None:
        model = xgb.train({"tree_method": "hist", **model_params}, dtrain, rounds)
        params = {
            **model_params,
            "process_type": "update",
            "updater": "refresh",
            "refresh_leaf": refresh_leaf,
        }
        pred = {}
        for device in ("cpu", "cuda"):
            booster = xgb.train(
                {**params, "device": device}, dnew, rounds, xgb_model=model
            )
            pred[device] = booster.predict(dnew)
        np.testing.assert_allclose(pred["cuda"], pred["cpu"], rtol=1e-4, atol=1e-5)

    @pytest.mark.parametrize("refresh_leaf", [True, False])
    def test_refresh(self, refresh_leaf: bool) -> None:
        rng = np.random.default_rng(1994)
        X = rng.normal(size=(512, 8))
        X[rng.random(X.shape) < 0.1] = np.nan
        y = np.nan_to_num(X[:, 0]) + rng.normal(size=512)
        # Refresh on shifted labels so the statistics actually change.
        self.check_refresh({}, xgb.DMatrix(X, y), xgb.DMatrix(X, y + 1.0), refresh_leaf)

    @pytest.mark.parametrize("refresh_leaf", [True, False])
    def test_refresh_multiclass(self, refresh_leaf: bool) -> None:
        rng = np.random.default_rng(1994)
        X = rng.normal(size=(512, 8))
        y = np.digitize(X[:, 0] + rng.normal(size=512), [-0.5, 0.5])
        params = {"objective": "multi:softprob", "num_class": 3}
        self.check_refresh(
            params, xgb.DMatrix(X, y), xgb.DMatrix(X, (y + 1) % 3), refresh_leaf
        )

    @pytest.mark.parametrize("refresh_leaf", [True, False])
    def test_refresh_pruned(self, refresh_leaf: bool) -> None:
        # A large gamma prunes nodes, so freed ids get reused in the tree.
        rng = np.random.default_rng(1994)
        X = rng.normal(size=(1024, 8))
        y = X[:, 0] + 0.5 * X[:, 1] + rng.normal(size=1024)
        params = {"gamma": 2.0, "max_depth": 6}
        self.check_refresh(
            params, xgb.DMatrix(X, y), xgb.DMatrix(X, y + 1.0), refresh_leaf
        )

    @pytest.mark.parametrize("refresh_leaf", [True, False])
    def test_refresh_categorical(self, refresh_leaf: bool) -> None:
        rng = np.random.default_rng(1994)
        n = 1024
        cat = rng.integers(0, 6, size=n)
        X = pd.DataFrame(
            {
                "c": pd.Series(cat).astype("category"),
                "x": rng.normal(size=n),
            }
        )
        y = np.isin(cat, [1, 4]).astype(np.float64) + rng.normal(size=n) * 0.1
        dtrain = xgb.DMatrix(X, y, enable_categorical=True)
        dnew = xgb.DMatrix(X, y + 1.0, enable_categorical=True)
        self.check_refresh({"max_cat_to_onehot": 1}, dtrain, dnew, refresh_leaf)

    def test_refresh_sparse_row_with_duplicates(self) -> None:
        # Each row has as many entries as columns, but both sit in column 0.
        rng = np.random.default_rng(1994)
        X = rng.normal(size=(256, 2))
        y = X[:, 1] + rng.normal(size=256) * 0.1
        model = xgb.train({"tree_method": "hist", "max_depth": 1}, xgb.DMatrix(X, y), 1)
        n = 64
        indptr = np.arange(0, 2 * n + 1, 2)
        indices = np.zeros(2 * n, dtype=np.int32)
        data = rng.normal(size=2 * n)
        csr = sp.csr_matrix((data, indices, indptr), shape=(n, 2))
        dnew = xgb.DMatrix(csr, rng.normal(size=n))
        params = {"process_type": "update", "updater": "refresh"}
        pred = {}
        for device in ("cpu", "cuda"):
            booster = xgb.train({**params, "device": device}, dnew, 1, xgb_model=model)
            pred[device] = booster.predict(dnew)
        np.testing.assert_allclose(pred["cuda"], pred["cpu"], rtol=1e-4, atol=1e-5)

    def test_refresh_split_feature_duplicated(self) -> None:
        # The split feature sits twice in every row, with opposite signs. The CPU uses the
        # last entry, so a kernel that picks the first one sends each row the other way.
        rng = np.random.default_rng(1994)
        X = rng.normal(size=(256, 2))
        y = X[:, 0] + rng.normal(size=256) * 0.1
        model = xgb.train({"tree_method": "hist", "max_depth": 1}, xgb.DMatrix(X, y), 1)
        n = 64
        indptr = np.arange(0, 2 * n + 1, 2)
        indices = np.zeros(2 * n, dtype=np.int32)
        data = np.tile([-3.0, 3.0, 3.0, -3.0], n // 2)
        csr = sp.csr_matrix((data, indices, indptr), shape=(n, 2))
        dnew = xgb.DMatrix(csr, rng.normal(size=n))
        params = {"process_type": "update", "updater": "refresh"}
        pred = {}
        for device in ("cpu", "cuda"):
            booster = xgb.train({**params, "device": device}, dnew, 1, xgb_model=model)
            pred[device] = booster.predict(dnew)
        np.testing.assert_allclose(pred["cuda"], pred["cpu"], rtol=1e-4, atol=1e-5)

    def test_predict_split_feature_duplicated(self) -> None:
        # The GPU predictor reads features with the same accessor as refresh, so it must also
        # take the last entry. Narrow rows go through shared memory, which already does, so
        # use enough columns to reach the accessor, and three copies so a search that stops
        # at the first match lands on the middle one.
        rng = np.random.default_rng(1994)
        n_features = 512
        X = rng.normal(size=(256, n_features))
        y = X[:, 0] + rng.normal(size=256) * 0.1
        model = xgb.train({"tree_method": "hist", "max_depth": 1}, xgb.DMatrix(X, y), 1)
        n = 64
        indptr = np.arange(0, 3 * n + 1, 3)
        indices = np.zeros(3 * n, dtype=np.int32)
        data = np.tile([-3.0, -3.0, 3.0, 3.0, 3.0, -3.0], n // 2)
        csr = sp.csr_matrix((data, indices, indptr), shape=(n, n_features))
        pred = {}
        for device in ("cpu", "cuda"):
            model.set_param({"device": device})
            # A new DMatrix each time, the prediction cache would return the CPU result.
            pred[device] = model.predict(xgb.DMatrix(csr))
        np.testing.assert_allclose(pred["cuda"], pred["cpu"], rtol=1e-6)

    def test_refresh_external_memory_unsorted(self, tmp_path: Any) -> None:
        # External memory pages keep the input order of each row, so the GPU kernel can't
        # assume sorted feature indices. Rows here list their features in reverse.
        rng = np.random.default_rng(1994)
        n_features = 4
        X = rng.normal(size=(512, n_features))
        y = X[:, 0] - X[:, 1] + rng.normal(size=512) * 0.1
        model = xgb.train({"tree_method": "hist", "max_depth": 3}, xgb.DMatrix(X, y), 2)

        def reversed_csr(part: np.ndarray) -> sp.csr_matrix:
            n = part.shape[0]
            indices = np.tile(np.arange(n_features)[::-1], n).astype(np.int32)
            data = part[:, ::-1].ravel()
            indptr = np.arange(0, n * n_features + 1, n_features)
            return sp.csr_matrix((data, indices, indptr), shape=part.shape)

        parts = [
            (reversed_csr(X[i : i + 128]), y[i : i + 128]) for i in range(0, 512, 128)
        ]
        assert not parts[0][0].has_sorted_indices

        class Iter(xgb.DataIter):
            def __init__(self) -> None:
                self._it = 0
                super().__init__(cache_prefix=str(tmp_path / "cache"))

            def next(self, input_data: Any) -> bool:
                if self._it == len(parts):
                    return False
                input_data(data=parts[self._it][0], label=parts[self._it][1])
                self._it += 1
                return True

            def reset(self) -> None:
                self._it = 0

        dext = xgb.DMatrix(Iter())
        params = {"process_type": "update", "updater": "refresh"}
        pred = {}
        for device in ("cpu", "cuda"):
            booster = xgb.train({**params, "device": device}, dext, 2, xgb_model=model)
            # Predict on sorted in-memory data with the CPU, so only refresh differs.
            booster.set_param({"device": "cpu"})
            pred[device] = booster.predict(xgb.DMatrix(X))
        np.testing.assert_allclose(pred["cuda"], pred["cpu"], rtol=1e-4, atol=1e-5)
