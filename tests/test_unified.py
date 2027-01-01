from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from agi_ai.train import code, memory, world
from agi_ai.unified import UnifiedModel


def test_context_and_gradient():
    model = UnifiedModel()
    for x, v, k, y in (memory(32), world(16)):
        p = model(x, v, k)
        assert torch.allclose(p.sum(1), torch.ones(len(y)))
        assert torch.allclose(p, model(x.flip(1), v.flip(1), k))
        model.zero_grad()
        p[torch.arange(len(y)), y].sum().backward()
        assert model.score[0].weight.grad.abs().sum() > 0


def test_no_future_byte():
    x, v, k, y = code(["cognition"])
    raw = Path("src/agi_ai/cognition.py").read_bytes()
    assert y.tolist() == list(raw[68:])
    assert v[0].tolist() == list(raw[4:68])
    assert k == 256
    assert x[0, :, 0].max() <= 1


def test_routing_shape():
    before = torch.eye(5, dtype=torch.long)
    p = UnifiedModel().transition(before, before.flip(1), before[0])
    assert p.shape == (5, 2)


def test_fresh_calibration():
    model = UnifiedModel()
    x = torch.zeros(1, 3, 5)
    x[:, :, 3] = torch.tensor([0.25, 0.75, 0.75])
    assert model.calibrated_votes(x, torch.tensor([[0, 1, 1]])).argmax(1).item() == 1
    assert x[0, 0, 3] == 0.25


def test_suffix_memory_is_frozen_and_backs_off():
    from agi_ai.unified import SuffixMemory

    store = SuffixMemory([b"abcdefghx", b"abcdefghx", b"abcdefgiy"])
    size = len(store.counts)
    p = store.read(torch.tensor([list(b"abcdefgh"), list(b"zzzzzzzz")]))
    assert len(store.counts) == size
    assert torch.allclose(p.sum(1), torch.ones(2))
    assert p[0, 120] > p[1, 120]
    assert abs(p[1, 120].item() - 2 / 3) < 1e-6


def test_hybrid_can_reach_unseen_bytes():
    from agi_ai.unified import HybridModel

    model = HybridModel()
    x = torch.zeros(2, 64, 5)
    v = torch.zeros(2, 64, dtype=torch.long)
    p = model(x, v, 256)
    assert (p > 0).all()
    assert torch.allclose(p.sum(1), torch.ones(2))
    (-p[:, 42].log().mean()).backward()
    assert model.context[0].weight.grad.abs().sum() > 0
