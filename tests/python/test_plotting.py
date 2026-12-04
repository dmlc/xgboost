import numpy as np
import pytest

import xgboost as xgb
from xgboost import testing as tm
from xgboost.testing.plotting import run_categorical

try:
    import matplotlib

    matplotlib.use("Agg")
    from graphviz import Source
    from matplotlib.axes import Axes
except ImportError:
    pass

pytestmark = pytest.mark.skipif(**tm.no_multiple(tm.no_matplotlib(), tm.no_graphviz()))


class TestPlotting:
    @staticmethod
    def _check_tree_plot(booster: xgb.Booster, with_stats: bool = False) -> None:
        graph = xgb.to_graphviz(booster, tree_idx=0, with_stats=with_stats)
        assert isinstance(graph, Source)

        ax = xgb.plot_tree(booster, tree_idx=0, with_stats=with_stats)
        assert isinstance(ax, Axes)

    def test_plotting(self) -> None:
        m, _ = tm.load_agaricus(__file__)
        booster = xgb.train(
            {"max_depth": 2, "eta": 1, "objective": "binary:logistic"},
            m,
            num_boost_round=2,
        )

        ax = xgb.plot_importance(booster)
        assert isinstance(ax, Axes)
        assert ax.get_title() == "Feature importance"
        assert ax.get_xlabel() == "Importance score"
        assert ax.get_ylabel() == "Features"
        assert len(ax.patches) == 4

        ax = xgb.plot_importance(booster, color="r", title="t", xlabel="x", ylabel="y")
        assert isinstance(ax, Axes)
        assert ax.get_title() == "t"
        assert ax.get_xlabel() == "x"
        assert ax.get_ylabel() == "y"
        assert len(ax.patches) == 4
        for p in ax.patches:
            assert p.get_facecolor() == (1.0, 0, 0, 1.0)  # red

        ax = xgb.plot_importance(
            booster, color=["r", "r", "b", "b"], title=None, xlabel=None, ylabel=None
        )
        assert isinstance(ax, Axes)
        assert ax.get_title() == ""
        assert ax.get_xlabel() == ""
        assert ax.get_ylabel() == ""
        assert len(ax.patches) == 4
        assert ax.patches[0].get_facecolor() == (1.0, 0, 0, 1.0)  # red
        assert ax.patches[1].get_facecolor() == (1.0, 0, 0, 1.0)  # red
        assert ax.patches[2].get_facecolor() == (0, 0, 1.0, 1.0)  # blue
        assert ax.patches[3].get_facecolor() == (0, 0, 1.0, 1.0)  # blue

        self._check_tree_plot(booster)

        # Regression test: a single extra graphviz kwarg (with no `rankdir`
        # passed) used to be silently dropped from `graph_attrs`. Assert it
        # actually shows up in the rendered DOT source.
        graph = xgb.to_graphviz(booster, tree_idx=0, size="7,7")
        assert "size=" in graph.source

        # Also check it still works alongside other extra kwargs and `rankdir`.
        graph = xgb.to_graphviz(booster, tree_idx=0, size="7,7", rankdir="LR")
        assert "size=" in graph.source
        assert "rankdir=" in graph.source

        X = np.arange(64, dtype=np.float32).reshape(32, 2)
        y = np.column_stack((X[:, 0], -X[:, 0]))
        booster = xgb.train(
            {
                "max_depth": 1,
                "multi_strategy": "multi_output_tree",
                "tree_method": "hist",
            },
            xgb.DMatrix(X, y),
            num_boost_round=1,
        )
        self._check_tree_plot(booster, with_stats=True)

    def test_importance_plot_lim(self) -> None:
        np.random.seed(1)
        dm = xgb.DMatrix(np.random.randn(100, 100), label=[0, 1] * 50)
        bst = xgb.train({}, dm)
        assert len(bst.get_fscore()) == 71
        ax = xgb.plot_importance(bst)
        assert ax.get_xlim() == (0.0, 11.0)
        assert ax.get_ylim() == (-1.0, 71.0)

        ax = xgb.plot_importance(bst, xlim=(0, 5), ylim=(10, 71))
        assert ax.get_xlim() == (0.0, 5.0)
        assert ax.get_ylim() == (10.0, 71.0)

    def test_importance_plot_show_values(self) -> None:
        importance = {"f0": 0.02, "f1": 0.05, "f2": 0.1}
        ax = xgb.plot_importance(importance, show_values=True)
        ax.figure.canvas.draw()
        renderer = ax.figure.canvas.get_renderer()

        assert [text.get_text() for text in ax.texts] == ["0.02", "0.05", "0.1"]
        for bar, text in zip(ax.patches, ax.texts):
            bar_bbox = bar.get_window_extent(renderer)
            text_bbox = text.get_window_extent(renderer)
            assert bar_bbox.x1 < text_bbox.x0  # text is positioned after the bar
            assert text_bbox.x1 <= ax.bbox.x1  # and before the axis ends

    @pytest.mark.parametrize("second_weight", [2.0, -1.0])
    def test_importance_plot_signed_limits(self, second_weight: float) -> None:
        importance = {"load": -3.0, "speed": second_weight}
        ax = xgb.plot_importance(importance)
        left, right = ax.get_xlim()

        assert left < min(importance.values())
        assert right >= max(0.0, max(importance.values()))

    def test_importance_plot_max_num_features(self) -> None:
        importance = {"f0": 0.02, "f1": 0.05, "f2": 0.1}

        # `max_num_features=0` used to silently show every feature instead of
        # raising, since `tuples[-0:]` is the same as `tuples[0:]`.
        with pytest.raises(ValueError, match="max_num_features"):
            xgb.plot_importance(importance, max_num_features=0)
        with pytest.raises(ValueError, match="max_num_features"):
            xgb.plot_importance(importance, max_num_features=-1)

        ax = xgb.plot_importance(importance, max_num_features=2)
        assert len(ax.patches) == 2

    @pytest.mark.skipif(**tm.no_pandas())
    def test_categorical(self) -> None:
        run_categorical("approx", "cpu")
