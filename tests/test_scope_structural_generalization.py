"""Invariants of the structured-frame learned routing candidate."""
import random

import pytest

torch = pytest.importorskip("torch")

from experiments.scope_structural_generalization.run import (
    FrameRouter,
    exact,
    objective,
    plan,
    tensor_batch,
    variants,
)
from experiments.scope_structural_generalization.run import test_quads as build_quads


def test_scoped_input_and_oracle_invariant():
    cases, tries = build_quads(99181, 4, 8, 8)
    assert tries >= 8
    for rows, quad, pairs in cases:
        assert len(set(quad.prompts)) == 4
        assert quad.answers[0] == quad.answers[2]
        assert quad.answers[1] == quad.answers[3]
        assert [values[i] for i in exact(*rows[0]) for _, values in rows[:1]] == pairs[0]


def test_router_shared_shape_and_gradient():
    rng = random.Random(11)
    rows = [variants(*plan(rng, 2, 4))[i % 4] for i in range(8)]
    event, target, slots, names, frames, _ = tensor_batch(rows, 4, 2)
    for declared in (True, False):
        model = FrameRouter(declared)
        assert sum(p.numel() for p in model.parameters()) == 9
        probs = model(event, slots, names, frames)
        assert probs.shape == (8, 2, slots)
        assert torch.all(probs >= 0)
        loss = objective(probs, target)
        loss.backward()
        assert torch.isfinite(model.score.grad).all()
        assert model.score.grad.abs().sum() > 0


def test_hard_known_geometry_matches_stack_at_new_depth():
    rng = random.Random(17)
    rows = [variants(*plan(rng, 8, 16, width=4))[i % 4] for i in range(8)]
    event, labels, slots, names, frames, _ = tensor_batch(rows, 16, 8)
    model = FrameRouter(True)
    # This is an operator regression, NOT a learned-model score.
    with torch.no_grad():
        model.score.copy_(torch.tensor([[-10., 30., 30.],
                                        [-10., -100., 30.],
                                        [-10., 0., 30.]]))
    assert torch.equal(model(event, slots, names, frames, hard=True).argmax(-1), labels)
