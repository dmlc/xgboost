import os
import subprocess
import sys
from typing import List

from test_utils import PY_PACKAGE, ROOT, cd, print_time, record_time


class TypeCheckPaths:
    """The paths mypy runs on."""

    MYPY = (
        # core
        "python-package/",
        # tests
        "tests/python/generate_models.py",
        "tests/python/test_model_compatibility.py",
        "tests/python/test_collective.py",
        "tests/python/test_demos.py",
        "tests/python/test_data_iterator.py",
        "tests/python/test_multi_target.py",
        "tests/python/test_intercept.py",
        "tests/python/test_model_io.py",
        "tests/python/test_ordinal.py",
        "tests/python/test_interaction_constraints.py",
        "tests/python/test_config.py",
        "tests/python/test_tree_regularization.py",
        "tests/python/test_quantile_dmatrix.py",
        "tests/python/test_pickling.py",
        "tests/python/test_openmp.py",
        "tests/python/with_omp_limit.py",
        "tests/python/test_with_scipy.py",
        "tests/python/test_with_shap.py",
        "tests/python/test_with_polars.py",
        "tests/python/test_with_modin.py",
        "tests/python/test_early_stopping.py",
        "tests/python/test_training_continuation.py",
        "tests/python/test_interpret.py",
        "tests/python/test_monotone_constraints.py",
        "tests/python/test_plotting.py",
        "tests/python/test_tracker.py",
        "tests/python/test_shap.py",
        "tests/python/test_eval_metrics.py",
        "tests/python/test_updaters.py",
        "tests/python/test_linear.py",
        "tests/python/test_survival.py",
        "tests/python/test_parse_tree.py",
        "tests/python-gpu/",
        "tests/test_distributed/test_with_dask/",
        "tests/test_distributed/test_with_spark/test_data.py",
        "tests/test_distributed/test_with_spark/utils.py",
        "tests/test_distributed/test_gpu_with_dask/",
        "tests/cross-platform/test_cross_platform_model.py",
        # demo
        "demo/dask/",
        "demo/guide-python/",
        "demo/aft_survival/",
        "demo/multiclass_classification/train.py",
        "demo/kaggle-higgs/",
        "demo/rmm_plugin/",
        # CI
        "ops/",
    )


def check_cmd_print_failure_assistance(cmd: List[str]) -> bool:
    if subprocess.run(cmd).returncode == 0:
        return True

    subprocess.run([cmd[0], "--version"])
    msg = """
Please run the following command on your machine to address the error:

    """
    msg += " ".join(cmd)
    print(msg, file=sys.stderr)
    return False


@record_time
@cd(PY_PACKAGE)
def run_mypy(rel_path: str) -> bool:
    cmd = ["mypy", os.path.join(ROOT, rel_path)]
    return check_cmd_print_failure_assistance(cmd)


@record_time
def main() -> None:
    mypy_results = [run_mypy(path) for path in TypeCheckPaths.MYPY]
    if not all(mypy_results):
        sys.exit(-1)


if __name__ == "__main__":
    try:
        main()
    finally:
        print_time()
