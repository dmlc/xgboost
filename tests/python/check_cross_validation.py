"""Run the cross-validation demo and check its custom metric in the same process."""

import sys
from runpy import run_path

import numpy as np

import xgboost

if __name__ == "__main__":
    demo = run_path(sys.argv[1], run_name="__main__")
    margins = np.array([-0.25, 0.0, 0.25, -1.0])
    data = xgboost.DMatrix(margins[:, None], label=[0, 0, 1, 0])
    evalerror = demo["evalerror"]
    np.testing.assert_equal(evalerror(margins, data), ("error", 0.0))
    data.set_label([0, 0, 1, 1])
    np.testing.assert_equal(evalerror(margins, data), ("error", 0.25))
