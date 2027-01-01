import pytest

torch = pytest.importorskip("torch")


def test_nested_pair_and_gradient():
    from agi_ai.nested_raw_structure import RawNestedBinding
    from experiments.nested_raw_structure.run import TEST, panel
    x, y, _ = panel(12, 4, (3,), TEST)
    assert y.reshape(-1, 2).sum(1).eq(1).all()
    a = RawNestedBinding(relational=True)
    b = RawNestedBinding(relational=False)
    assert sum(p.numel() for p in a.parameters()) == sum(p.numel() for p in b.parameters())
    z = a(x)
    z.sum().backward()
    assert z.shape == y.shape
    assert torch.isfinite(a.embedding.weight.grad).all()
