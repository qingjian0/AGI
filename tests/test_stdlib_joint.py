import pytest

torch = pytest.importorskip("torch")

from agi_ai.core import Core
from experiments.stdlib_joint.run import TEST, TRAIN, score


def test_source_split():
    assert set(TRAIN).isdisjoint(TEST)


def test_repeated_score():
    torch.set_num_threads(1)
    model = Core(24)
    held = {"tiny": torch.arange(22).reshape(2, 11)}
    assert score(model, held, 44) == score(model, held, 44)
