import os
from typing import Type, Union

import numpy as np
import pytest

import xgboost as xgb
from xgboost import testing as tm
from xgboost.compat import is_dataframe

pytestmark = pytest.mark.skipif(
    tm.no_arrow()["condition"] or tm.no_pandas()["condition"],
    reason=tm.no_arrow()["reason"] + " or " + tm.no_pandas()["reason"],
)

import pandas as pd
import pyarrow as pa
import pyarrow.csv as pc


def test_type_check() -> None:
    df = pd.DataFrame(
        [[0, 1, 2.0, 3.0], [1, 2, 3.0, 4.0]], columns=["a", "b", "c", "d"]
    )
    table = pa.Table.from_pandas(df)
    assert is_dataframe(table)


class TestArrowTable:
    @pytest.mark.parametrize(
        "string_type,offset_type",
        [(pa.string(), np.int32), (pa.large_string(), np.int64)],
    )
    def test_dictionary_names(
        self, string_type: pa.DataType, offset_type: Type[Union[np.int32, np.int64]]
    ) -> None:
        def make_dmatrix(names: pa.Array) -> xgb.DMatrix:
            column = pa.DictionaryArray.from_arrays([0], names)
            return xgb.DMatrix(pa.table({"cat": column}), enable_categorical=True)

        names = pa.array(["a", "b", None], type=string_type)
        # The prefix retains the validity bitmap, but both names are valid.
        dmat = make_dmatrix(names.slice(0, 2))
        categories = dmat.get_categories(export_to_arrow=True).to_arrow()[0][1]
        assert categories is not None
        assert categories.to_pylist() == ["a", "b"]

        with pytest.raises(ValueError, match="missing values"):
            make_dmatrix(names)
        with pytest.raises(ValueError, match="non-zero array offset"):
            make_dmatrix(names.slice(1, 1))

        # The array starts at element zero, but its first string starts at byte one.
        offsets = pa.py_buffer(np.array([1, 2], dtype=offset_type))
        names = pa.Array.from_buffers(
            string_type, 1, [None, offsets, pa.py_buffer(b"_a")]
        )
        with pytest.raises(ValueError, match="first byte offset must be zero"):
            make_dmatrix(names)

    def test_arrow_table(self) -> None:
        df = pd.DataFrame(
            [[0, 1, 2.0, 3.0], [1, 2, 3.0, 4.0]], columns=["a", "b", "c", "d"]
        )
        table = pa.Table.from_pandas(df)
        dm = xgb.DMatrix(table)
        assert dm.num_row() == 2
        assert dm.num_col() == 4

    @pytest.mark.parametrize("DMatrixT", [xgb.DMatrix, xgb.QuantileDMatrix])
    def test_arrow_table_with_custom_feature_names(
        self, DMatrixT: Type[xgb.DMatrix]
    ) -> None:
        table = pa.table({"a": [1, 2], "b": [1.0, 2.0]})
        dm = DMatrixT(table)
        assert dm.feature_names == ["a", "b"]

        dm = DMatrixT(table, feature_names=["x", "y"])
        assert dm.feature_names == ["x", "y"]
        assert dm.feature_types == ["int", "float"]

    def test_arrow_table_with_label(self) -> None:
        df = pd.DataFrame([[1, 2.0, 3.0], [2, 3.0, 4.0]], columns=["a", "b", "c"])
        table = pa.Table.from_pandas(df)
        label = np.array([0, 1])
        dm = xgb.DMatrix(table)
        dm.set_label(label)
        assert dm.num_row() == 2
        assert dm.num_col() == 3
        np.testing.assert_array_equal(dm.get_label(), np.array([0, 1]))

    def test_arrow_table_from_np(self) -> None:
        coldata = np.array(
            [[1.0, 1.0, 0.0, 0.0], [2.0, 0.0, 1.0, 0.0], [3.0, 0.0, 0.0, 1.0]]
        )
        cols = list(map(pa.array, coldata))
        table = pa.Table.from_arrays(cols, ["a", "b", "c"])
        dm = xgb.DMatrix(table)
        assert dm.num_row() == 4
        assert dm.num_col() == 3

    @pytest.mark.parametrize("DMatrixT", [xgb.DMatrix, xgb.QuantileDMatrix])
    def test_arrow_train(self, DMatrixT: Type[xgb.DMatrix]) -> None:
        import pandas as pd

        rows = 100
        X = pd.DataFrame(
            {
                "A": np.random.randint(0, 10, size=rows),
                "B": np.random.randn(rows),
                "C": np.random.permutation([1, 0] * (rows // 2)),
            }
        )
        y = pd.Series(np.random.randn(rows))

        table = pa.Table.from_pandas(X)
        dtrain1 = DMatrixT(table)
        dtrain1.set_label(pa.Table.from_pandas(pd.DataFrame(y)))
        bst1 = xgb.train({}, dtrain1, num_boost_round=10)
        preds1 = bst1.predict(DMatrixT(X))

        dtrain2 = DMatrixT(X, y)
        bst2 = xgb.train({}, dtrain2, num_boost_round=10)
        preds2 = bst2.predict(DMatrixT(X))

        np.testing.assert_allclose(preds1, preds2)

        preds3 = bst2.inplace_predict(table)
        np.testing.assert_allclose(preds1, preds3)
        assert bst2.feature_names == ["A", "B", "C"]
        assert bst2.feature_types == ["int", "float", "int"]

        for invalid in [
            table.rename_columns(["x", "y", "z"]),
            table.select(["C", "B", "A"]),
        ]:
            with pytest.raises(ValueError, match="feature_names mismatch"):
                bst2.inplace_predict(invalid)
            np.testing.assert_allclose(
                bst2.inplace_predict(invalid, validate_features=False),
                bst2.inplace_predict(invalid.to_pandas().to_numpy()),
            )

    @pytest.mark.parametrize("DMatrixT", [xgb.DMatrix, xgb.QuantileDMatrix])
    def test_arrow_unsupported_dtype(self, DMatrixT: Type[xgb.DMatrix]) -> None:
        table = pa.table({"a": [1.0, 2.0], "b": ["x", "y"], "c": [1, 2]})
        with pytest.raises(ValueError, match="Invalid columns:b: string$"):
            DMatrixT(table)

        table = pa.table({"a": pa.array([1, 2], pa.date32())})
        with pytest.raises(ValueError, match="Invalid columns:a: date32"):
            DMatrixT(table)

        table = pa.table({"a": pa.array([1, 2]).dictionary_encode()})
        with pytest.raises(
            ValueError, match="Invalid columns:a: dictionary<values=int64"
        ):
            DMatrixT(table, enable_categorical=True)

    def test_arrow_survival(self) -> None:
        data = os.path.join(tm.data_dir(__file__), "veterans_lung_cancer.csv")
        table = pc.read_csv(data)
        y_lower_bound = table["Survival_label_lower_bound"]
        y_upper_bound = table["Survival_label_upper_bound"]
        X = table.drop(["Survival_label_lower_bound", "Survival_label_upper_bound"])

        dtrain = xgb.DMatrix(
            X, label_lower_bound=y_lower_bound, label_upper_bound=y_upper_bound
        )
        y_np_up = dtrain.get_float_info("label_upper_bound")
        y_np_low = dtrain.get_float_info("label_lower_bound")
        np.testing.assert_equal(y_np_up, y_upper_bound.to_pandas().values)
        np.testing.assert_equal(y_np_low, y_lower_bound.to_pandas().values)
