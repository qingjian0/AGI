import pytest

torch = pytest.importorskip("torch")
from agi_ai.capacity import RelationState, bank_encode, hard_lookup, sample
from agi_ai.state import advance


def test_sample_recovered_from_observations():
    torch.manual_seed(11)
    pairs, q, t = sample(16, 32, 40, True)
    inferred = torch.zeros_like(t)
    for row in pairs.transpose(0, 1):
        inferred.scatter_(1, row[:, :1], row[:, 1:])
    assert torch.equal(inferred, t)
    original = q
    for _ in range(32):
        q = advance(t, q)
    assert torch.equal(q, original)


def test_partition_equivalence():
    m = RelationState(16, 256)
    pairs, q, _ = sample(8, 12, 8)
    state = bank_encode(m, pairs, 1)
    assert torch.allclose(m.encode(pairs), state[:, 0])
    assert torch.equal(hard_lookup(m, state, q, 1), m.lookup(state[:, 0], q, 1).argmax(1))


def test_partition_isolation():
    m = RelationState(16, 256)
    pairs = torch.tensor([[[1, 2], [5, 3], [4, 2]]])
    s = bank_encode(m, pairs, 4)
    assert torch.allclose(s[:, 1], m.encode(pairs[:, :2]))
    assert torch.allclose(s[:, 0], m.encode(pairs[:, 2:]))
    assert not s[:, 2:].any()


def test_balanced_routing_uses_only_first_key_order():
    from agi_ai.capacity import balanced_routes

    pairs = torch.tensor([[[16, 1], [16, 2], [32, 0], [48, 0], [64, 0]]])
    r = balanced_routes(pairs, 3)
    assert r[0, [16, 32, 48, 64]].tolist() == [0, 1, 2, 0]
    pairs[:, :, 1] = 255
    assert torch.equal(r, balanced_routes(pairs, 3))
