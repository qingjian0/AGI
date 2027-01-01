import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
spec = importlib.util.spec_from_file_location(
    "partition_transfer",
    Path(__file__).resolve().parents[1] / "experiments/partition_transfer/run.py",
)
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


def test_identical_initial_writers_and_cost():
    torch.manual_seed(13)
    base = study.Core(8)
    torch.manual_seed(13)
    shared = study.PartitionCore(8, "shared")
    torch.manual_seed(13)
    split = study.PartitionCore(8, "partition")
    pairs = torch.randint(256, (2, 10, 2))
    torch.testing.assert_close(base.encode(pairs), shared.encode(pairs))
    torch.testing.assert_close(base.encode(pairs), split.encode(pairs))
    assert study.params(shared)["params"] == study.params(split)["params"]
    assert study.params(shared)["state_bytes"] == study.params(split)["state_bytes"]
    split.task = 1
    split.encode(pairs).square().mean().backward()
    for p in split.writers[1].parameters():
        assert p.grad is None or p.grad.abs().sum() == 0
