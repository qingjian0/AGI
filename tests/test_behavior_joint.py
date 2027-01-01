import pytest

torch = pytest.importorskip("torch")

from experiments.behavior_joint.run import programs
from experiments.behavior_joint.structured import features


def test_counterfactual_pairs():
    for held in (False, True):
        x, y = programs(123, 32, held)
        assert torch.equal(x[::2].sort(1).values, x[1::2].sort(1).values)
        assert torch.equal(y[::2], 1 - y[1::2])
        parsed = features(x).reshape(-1, 4, 10).argmax(-1)
        selected = torch.where(parsed[:, 0] < parsed[:, 1], parsed[:, 2], parsed[:, 3])
        assert torch.equal(selected % 2, y)
