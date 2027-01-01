import pytest

torch = pytest.importorskip("torch")
from agi_ai.cognition_retention import prediction_preservation


def test_self_distribution_and_frozen_teacher():
    s = torch.randn(2, 3, 5, dtype=torch.float64, requires_grad=True)
    t = s.detach().clone().requires_grad_()
    y = t.argmax(-1)
    mask = torch.ones_like(y, dtype=torch.bool)
    loss = prediction_preservation(s, t, y, mask)
    loss.backward()
    assert abs(float(loss.detach())) < 1e-12
    assert s.grad.abs().max() < 1e-12
    assert t.grad is None


def test_reliability_gate_and_mask_have_no_gradient():
    t = torch.tensor([[[8., 0.], [8., 0.], [8., 0.]]])
    s = torch.zeros_like(t, requires_grad=True)
    y = torch.tensor([[0, 1, 0]])
    mask = torch.tensor([[True, True, False]])
    loss = prediction_preservation(s, t, y, mask, reliable_only=True)
    loss.backward()
    assert s.grad[0, 0].abs().sum() > 0
    assert s.grad[0, 1:].abs().sum() == 0
    zero = prediction_preservation(s, t, torch.ones_like(y), mask, reliable_only=True)
    assert zero.item() == 0


def test_incompatible_shape():
    with pytest.raises(ValueError):
        prediction_preservation(torch.zeros(2, 3), torch.zeros(2, 4),
                                torch.zeros(2, dtype=torch.long), torch.ones(2, dtype=torch.bool))
