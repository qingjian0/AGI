import pytest

torch = pytest.importorskip("torch")
from agi_ai.routing import Router
from agi_ai.unified import HybridModel


def test_initial_and_constant():
    p = torch.rand(3, 9, 12).softmax(-1)
    for dynamic in (True, False):
        router = Router(dynamic)
        assert torch.allclose(router(*p), HybridModel.fuse(*p))
        assert torch.allclose(router(*p).sum(-1), torch.ones(9))


def test_learn_and_reload():
    a = torch.tensor([[0.99, 0.01], [0.01, 0.99]])
    b = 1 - a
    y = torch.tensor([1, 0])
    for dynamic in (True, False):
        r = Router(dynamic)
        r.fit(a, b, b, y)
        assert torch.equal(r(a, b, b).argmax(1), y)
        other = Router(dynamic)
        other.load_state_dict(r.state_dict())
        assert torch.equal(other(a, b, b), r(a, b, b))
