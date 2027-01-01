import pytest

torch = pytest.importorskip("torch")

from torch.nn import functional as F

from agi_ai.core import graph, rules
from agi_ai.indexed_core import IndexedCore


def objective(model, byte, edges, nodes, kind, pairs, q, y):
    z, h = model.edge(model.encode(edges), nodes[:, 0], kind)
    return (F.cross_entropy(model.language(byte[:, :-1]), byte[:, -1])
            + F.cross_entropy(z, nodes[:, 1]) + F.binary_cross_entropy_with_logits(
                h, torch.zeros_like(h)) + F.cross_entropy(model.infer(pairs, q), y))


def test_compiled_core_matches_raw_latest_gradients():
    torch.manual_seed(13)
    fast = IndexedCore(8).double()
    slow = IndexedCore(8, compiled=False).double()
    slow.load_state_dict(fast.state_dict())
    byte = torch.randint(256, (5, 32))
    edges, nodes, kind = graph(5, 6)
    pairs, q, y = rules(5)
    inputs = (byte, edges, nodes, kind, pairs, q, y)
    a, b = objective(fast, *inputs), objective(slow, *inputs)
    assert torch.allclose(a, b, atol=1e-10, rtol=1e-10)
    a.backward()
    b.backward()
    for (name, p), (_, ref) in zip(fast.named_parameters(), slow.named_parameters(), strict=True):
        if p.grad is None:
            assert ref.grad is None, name
        else:
            assert torch.allclose(p.grad, ref.grad, atol=1e-7, rtol=1e-7), name
    assert fast.embedding.weight.grad is not None


def test_all_heads_support_same_state_and_reject_unsupported_writes():
    model = IndexedCore(8)
    pairs = torch.randint(256, (3, 10, 2))
    state = model.encode(pairs)
    assert model.lookup(state, torch.tensor([0, 1, 2]), 3).shape == (3, 256)
    with pytest.raises(ValueError):
        model.encode(pairs, additive=True)
