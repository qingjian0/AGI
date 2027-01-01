import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
spec = importlib.util.spec_from_file_location(
    "writer_saturation",
    Path(__file__).resolve().parents[1] / "experiments/writer_saturation/run.py",
)
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


def test_overlap_gain_orthogonal_and_colliding_keys():
    eye = torch.eye(3)
    routes = torch.zeros(3, dtype=torch.long)
    torch.testing.assert_close(study.overlap_gain(eye, routes), torch.ones(3))
    e = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    torch.testing.assert_close(study.overlap_gain(e, routes), torch.tensor([0.5, 0.5, 1.0]))
    torch.testing.assert_close(study.overlap_gain(e, torch.arange(3)), torch.ones(3))


def test_equal_learned_rate_reproduces_capacity_writer():
    from torch.nn import functional as F

    from agi_ai.capacity import bank_encode
    from agi_ai.state import RelationState

    torch.manual_seed(19)
    model = RelationState(8, 256)
    pairs = torch.randint(256, (3, 16, 2))
    routes = torch.arange(256) % 4
    e = F.normalize(model.embedding.weight, dim=-1)
    rate = model.score(model.write(e)).sigmoid().flatten()
    torch.testing.assert_close(
        study.encode(e, pairs, 4, routes, rate),
        bank_encode(model, pairs, 4, routes.expand(len(pairs), -1)),
    )
