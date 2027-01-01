import pytest

torch = pytest.importorskip("torch")
from agi_ai.compiled_rollout import HardRollout
from agi_ai.core import Core, graph
from agi_ai.indexed_core import IndexedCore


def test_random_cycles_and_stops():
    g = torch.Generator().manual_seed(123)
    a = torch.randint(32, (8, 32), generator=g)
    h = torch.rand(8, 32, generator=g) < .07
    start = torch.arange(32).expand(8, -1)
    frozen = HardRollout(a, h)
    for stop in (False, True):
        x, first = start, torch.full_like(start, -1)
        for i in range(257):
            if i in (0, 1, 2, 7, 32, 128, 256):
                y, t = frozen.run(start, i, stop=stop)
                assert torch.equal(x, y) and torch.equal(first, t)
            if stop:
                first = torch.where((first < 0) & h.gather(1, x), i, first)
            x = torch.where(first < 0, a.gather(1, x), x)


@pytest.mark.parametrize("mode", ["delta", "index", "mass"])
def test_model_decisions(mode):
    torch.manual_seed(23)
    m = Core(24) if mode == "delta" else IndexedCore(24, stop_mass=mode == "mass")
    pairs, _, kind = graph(4, 12)
    with torch.no_grad():
        state = m.encode(pairs)
        table = m.compile_rollout(state, kind)
        for n in range(128):
            x = torch.full((4,), n)
            z, h = m.edge(state, x, kind)
            assert torch.equal(z.argmax(1), table.successor[:, n])
            assert torch.equal(h > 0, table.halt[:, n])


def test_invalid_input():
    with pytest.raises(ValueError):
        HardRollout(torch.tensor([[2, 0]]), torch.zeros(1, 2, dtype=torch.bool))
    t = HardRollout(torch.tensor([[1, 0]]), torch.zeros(1, 2, dtype=torch.bool))
    with pytest.raises(ValueError):
        t.run(torch.tensor([[2]]), 1)
    y, h = t.run(torch.tensor([[0]]), 2**40 + 1)
    assert y.item() == 1 and h.item() == -1
