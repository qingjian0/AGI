import pytest

torch = pytest.importorskip("torch")
from agi_ai.state import RelationState, advance, delayed, episode


def test_gap():
    pairs, q, table = delayed(32)
    assert pairs.shape == (32, 60, 2)
    assert (pairs[:, 17:, 0] != q[:, None]).all()
    assert torch.equal(advance(table, q), pairs[:, 16, 1])
    assert (pairs[:, 16, 1] != pairs[:, 12, 1]).all()


def test_cycle_and_state():
    pairs, q, table = episode(16, 12, 48, True)
    v = q
    for _ in range(12):
        v = advance(table, v)
    assert torch.equal(v, q)
    m = RelationState()
    state = m.encode(pairs)
    assert state.shape == (16, 16, 16)
    logits = m.lookup(state, q, 2)
    logits.square().mean().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters())
    with pytest.raises(ValueError):
        m.lookup(state, q, 0)


def test_last_write():
    m = RelationState(12)
    with torch.no_grad():
        m.embedding.weight.copy_(torch.eye(12))
        m.score[-1].bias.fill_(30)
    pairs = torch.tensor([[[1, 2], [2, 3], [1, 4], [4, 5]]])
    state = m.encode(pairs)
    assert m.lookup(state, torch.tensor([1]), 2).argmax().item() == 5
