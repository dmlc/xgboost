import socket
import sys
from dataclasses import asdict
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

import xgboost as xgb
from xgboost import RabitTracker
from xgboost import testing as tm
from xgboost.collective import Config


def run_rabit_worker(rabit_env: dict, world_size: int) -> int:
    with xgb.collective.CommunicatorContext(**rabit_env):
        assert xgb.collective.get_world_size() == world_size
        assert xgb.collective.is_distributed()
        assert xgb.collective.get_processor_name() == socket.gethostname()
        ret = xgb.collective.broadcast("test1234", 0)
        assert str(ret) == "test1234"
        reduced = xgb.collective.allreduce(np.asarray([1, 2, 3]), xgb.collective.Op.SUM)
        assert np.array_equal(reduced, np.asarray([2, 4, 6]))
    return 0


@pytest.mark.skipif(**tm.no_loky())
def test_rabit_communicator() -> None:
    from loky import get_reusable_executor

    world_size = 2
    tracker = RabitTracker(host_ip="127.0.0.1", n_workers=world_size)
    tracker.start()
    workers = []

    with get_reusable_executor(max_workers=world_size) as pool:
        for _ in range(world_size):
            worker = pool.submit(
                run_rabit_worker, rabit_env=tracker.worker_args(), world_size=world_size
            )
            workers.append(worker)

        for worker in workers:
            assert worker.result() == 0


def test_find_nccl_namespace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    lib = ModuleType("nvidia.nccl.lib")
    # A namespace directory can disappear after import.
    lib.__path__ = [str(first), str(tmp_path / "missing"), str(second)]
    nccl = ModuleType("nvidia.nccl")
    monkeypatch.setattr(nccl, "lib", lib, raising=False)
    monkeypatch.setitem(sys.modules, "nvidia.nccl", nccl)

    assert xgb.collective._find_nccl() is None
    library = second / "libnccl.so.2"
    library.touch()
    assert xgb.collective._find_nccl() == str(library)

    lib.__file__ = None
    preferred = first / "libnccl.so"
    preferred.touch()
    assert xgb.collective._find_nccl() == str(preferred)

    del lib.__path__
    lib.__file__ = str(second / "__init__.py")
    assert xgb.collective._find_nccl() == str(library)


def test_config_serialization() -> None:
    cfg = Config(retry=1, timeout=2, tracker_host_ip="127.0.0.1", tracker_port=None)
    cfg1 = Config(**asdict(cfg))
    assert cfg == cfg1
