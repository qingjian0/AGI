"""Regressions for training-only contextual transition geometry."""
import pytest

torch = pytest.importorskip("torch")
from agi_ai.structural_objective import (
    forward_with_state,
    observed_prefix,
    transition_geometry,
)
from agi_ai.unified_sequence import UnifiedSequence


def test_prefix_excludes_teacher_answer():
    target = torch.tensor([[False, True, True, False], [False, False, True, False]])
    assert observed_prefix(target).tolist() == [[True, True, False, False], [True, True, True, False]]
    assert observed_prefix(target, language=True).all()


def test_transition_grad_and_mask_invariance():
    torch.manual_seed(3)
    ids = torch.tensor([[2, 4, 6, 8, 0], [3, 4, 6, 1, 0], [3, 4, 6, 7, 0]])
    obs = torch.tensor([[True, True, True, True, False]] * 3)
    model = UnifiedSequence(width=8)
    logits, state = forward_with_state(model, ids, obs)
    assert torch.equal(logits, model(ids, mask=obs))
    loss, counts = transition_geometry(state, ids, obs)
    assert sum(counts) > 0
    loss.backward()
    assert model.embedding.weight.grad.abs().sum() > 0
    ids[~obs] = -123
    logits2, state2 = forward_with_state(model, ids, obs)
    loss2, counts2 = transition_geometry(state2, ids, obs)
    assert torch.equal(logits, logits2)
    assert loss.item() == loss2.item()
    assert counts == counts2


def test_no_pairs_and_invalid_prefix():
    z = torch.randn(1, 4, 8, requires_grad=True)
    x = torch.arange(4)[None]
    mask = torch.ones_like(x, dtype=torch.bool)
    loss, counts = transition_geometry(z, x, mask)
    assert counts == (0, 0) and loss.item() == 0
    loss.backward()
    assert z.grad.abs().sum() == 0
    with pytest.raises(ValueError, match="contiguous"):
        forward_with_state(UnifiedSequence(width=8), x, torch.tensor([[True, False, True, False]]))


def test_shuffled_control_is_finite_and_hooks_are_removed():
    torch.manual_seed(17)
    model = UnifiedSequence(width=8)
    ids = torch.tensor([[5, 6, 7, 8], [8, 6, 7, 5], [5, 6, 7, 8], [8, 5, 6, 7]])
    obs = torch.ones_like(ids, dtype=torch.bool)
    _, state = forward_with_state(model, ids, obs)
    loss, _ = transition_geometry(state, ids, obs, corrupt=True)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    with pytest.raises(ValueError, match="outside"):
        forward_with_state(model, ids + 256, obs)
    assert not model.norm._forward_hooks
