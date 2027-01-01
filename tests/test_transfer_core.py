import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
spec = importlib.util.spec_from_file_location(
    "transfer_core", Path(__file__).resolve().parents[1] / "experiments/transfer_core/run.py"
)
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


def test_shared_projection_conflict_and_nonconflict():
    a = torch.tensor([1.0, 0.0])
    b = torch.tensor([-1.0, 0.0])
    assert torch.equal(study.projected([a, b]), torch.zeros(2))
    assert torch.equal(study.projected([a, a]), a)
    c = torch.tensor([0.0, 1.0])
    assert torch.equal(study.projected([a, c]), (a + c) / 2)
