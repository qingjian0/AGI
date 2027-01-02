import pytest

torch = pytest.importorskip("torch")

from experiments.semantic_retention.run import combine_gradients


def test_projection_removes_conflict():
    p = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    semantic = p[0]
    other = -2 * p[0] + p[1]
    cosine, conflict = combine_gradients([p], semantic, other, 0.35, True)
    assert conflict and cosine < 0
    torch.testing.assert_close(p.grad, torch.tensor([0.35, 1.0]))


def test_nonconflicting_gradients_unchanged():
    p = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    _, conflict = combine_gradients([p], p[0], p[0] + p[1], 0.35, True)
    assert not conflict
    torch.testing.assert_close(p.grad, torch.tensor([1.35, 1.0]))
