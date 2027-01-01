import pytest

torch = pytest.importorskip("torch")

from agi_ai.auto_writer import AutoWriter


def test_routing_does_not_use_task_id():
    torch.manual_seed(11)
    model = AutoWriter(24)
    pairs = torch.randint(256, (4, 7, 2))
    expected = model.encode(pairs)
    for task in range(3):
        model.task = task
        assert torch.equal(expected, model.encode(pairs))
    expected.square().mean().backward()
    assert model.router[0].weight.grad is not None
    assert torch.isfinite(model.router[0].weight.grad).all()


def test_hard_routes_are_one_hot():
    model = AutoWriter(24)
    model.gate_mode = "hard"
    p = model.route(torch.randint(256, (4, 7, 2)))
    assert torch.equal(p.sum(-1), torch.ones(4))
    assert ((p == 0) | (p == 1)).all()
    with pytest.raises(ValueError):
        model.route(torch.empty(4, 0, 2, dtype=torch.long))
