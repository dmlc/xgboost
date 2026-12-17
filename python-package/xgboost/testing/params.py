"""Parameter strategies for training and prediction tests."""

import pytest

strategies = pytest.importorskip("hypothesis.strategies")


# Omit row subsampling from updater tests since it can increase training loss.
exact_parameter_strategy = strategies.fixed_dictionaries(
    {
        "nthread": strategies.integers(1, 4),
        "max_depth": strategies.integers(1, 11),
        "min_child_weight": strategies.floats(0.5, 2.0),
        "alpha": strategies.floats(1e-5, 2.0),
        "lambda": strategies.floats(1e-5, 2.0),
        "eta": strategies.floats(0.01, 0.5),
        "gamma": strategies.floats(1e-5, 2.0),
        "seed": strategies.integers(0, 10),
        "colsample_bytree": strategies.floats(0.5, 1.0),
        "colsample_bylevel": strategies.floats(0.5, 1.0),
    }
)

_hist_params = {
    "max_depth": strategies.integers(1, 11),
    # A single leaf can move the smooth L1 prediction away from the median and
    # increase training MAE. Keep 0 for unlimited leaves.
    "max_leaves": strategies.integers(0, 1024).filter(lambda n: n != 1),
    "max_bin": strategies.integers(2, 512),
    "grow_policy": strategies.sampled_from(["lossguide", "depthwise"]),
    "min_child_weight": strategies.floats(0.5, 2.0),
    "colsample_bytree": strategies.floats(0.5, 1.0),
    "colsample_bylevel": strategies.floats(0.5, 1.0),
}

hist_parameter_strategy = strategies.fixed_dictionaries(_hist_params)

hist_multi_parameter_strategy = strategies.fixed_dictionaries(
    {
        **_hist_params,
        "multi_strategy": strategies.sampled_from(
            ["multi_output_tree", "one_output_per_tree"]
        ),
    }
)

hist_cache_strategy = strategies.fixed_dictionaries(
    {"max_cached_hist_node": strategies.sampled_from([1, 4, 1024, 2**31])}
)

shap_parameter_strategy = strategies.fixed_dictionaries(
    {
        "max_depth": strategies.integers(1, 11),
        "max_leaves": strategies.integers(0, 256),
        "num_parallel_tree": strategies.sampled_from([1, 10]),
    }
)

cat_parameter_strategy = strategies.fixed_dictionaries(
    {
        "max_cat_to_onehot": strategies.integers(1, 128),
        "max_cat_threshold": strategies.integers(1, 128),
    }
)

lambdarank_parameter_strategy = strategies.fixed_dictionaries(
    {
        "lambdarank_unbiased": strategies.sampled_from([True, False]),
        "lambdarank_pair_method": strategies.sampled_from(["topk", "mean"]),
        "lambdarank_num_pair_per_sample": strategies.integers(1, 8),
        "lambdarank_bias_norm": strategies.floats(0.5, 2.0),
        "objective": strategies.sampled_from(
            ["rank:ndcg", "rank:map", "rank:pairwise"]
        ),
    }
).filter(
    lambda x: not (x["lambdarank_unbiased"] and x["lambdarank_pair_method"] == "mean")
)
