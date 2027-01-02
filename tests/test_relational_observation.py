import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

from experiments.relational_observation.run import Address, examples, table


def test_observations_identify_latest_relation_and_counterfactual():
    c, rows, ops, starts, y, old, changed = examples(np.random.default_rng(12), 64,
                                                     n=10, novel=True, counter=True)
    assert torch.equal(table(c, rows, ops, starts), y)
    assert torch.equal(table(c, rows, ops, starts, True), old)
    assert (y != changed).all()
    new = rows.clone()
    new[:, -1, 2] = c[torch.arange(64), changed]
    assert torch.equal(table(c, new, ops, starts), changed)
    assert (c.sum(-1) % 2 == 1).all()


def test_multi_hop_latest_relation_and_learnable_path():
    c, rows, ops, starts, y, _, _ = examples(np.random.default_rng(13), 16, depth=4)
    assert torch.equal(table(c, rows, ops, starts), y)
    model = Address()
    a = model(c, rows, ops, starts, True)
    b = model(c, rows, ops, starts, False)
    assert a.shape == (16, 6)
    assert torch.equal(a, b)
    torch.nn.functional.cross_entropy(a, y).backward()
    assert model.query.weight.grad is not None
    assert model.recency.grad is not None
