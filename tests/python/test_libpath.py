import importlib.util
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def libpath() -> ModuleType:
    source = (
        Path(__file__).parents[2]
        / "python-package"
        / "xgboost"
        / "libpath.py"
    )
    spec = importlib.util.spec_from_file_location("xgboost_libpath", source)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "value,expected",
    [
        ("1", True),
        ("true", True),
        ("yes", True),
        ("0", False),
        ("false", False),
        ("no", False),
        ("", False),
    ],
)
def test_is_sphinx_build_env_values(
    libpath: ModuleType, monkeypatch: pytest.MonkeyPatch, value: str, expected: bool
) -> None:
    monkeypatch.setenv("XGBOOST_BUILD_DOC", value)
    assert libpath.is_sphinx_build() is expected
