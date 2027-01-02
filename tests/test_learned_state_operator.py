import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from experiments.learned_state_operator.run import (
    InducedOperator,
    analytic,
    generate,
    tensors,
)


def test_disjoint_support_and_paired_counterfactual():
    for train in (True, False):
        ex, start, chain, answer, no_lookup = generate(
            np.random.default_rng(42), 64, 4, "seen", train=train
        )
        buckets = (1 << ex[..., 0]).sum(-1) % 5
        assert np.all((buckets != 0) == train)
        assert np.all(answer[:, 0] != answer[:, 1])
        keys = ex[np.arange(len(ex)), chain[:, 0], :, 0]
        assert np.all(start[..., None] != keys[:, None, :])
        assert no_lookup.shape == answer.shape
        pred, valid = analytic(ex, start, chain)
        assert valid.all()
        assert np.array_equal(pred, answer)


def test_same_parameter_budget_and_learned_gradients():
    ex, start, chain, answer, _ = generate(
        np.random.default_rng(7), 8, 3, "held_affine",
    )
    structured, dense = InducedOperator(True), InducedOperator(False)
    assert sum(p.numel() for p in structured.parameters()) == sum(
        p.numel() for p in dense.parameters()
    )
    for model in (structured, dense):
        logits = model(*tensors(ex, start[:, 0], chain))
        assert logits.shape == (8, 11)
        if model.structured:
            torch.testing.assert_close(logits.exp().sum(-1), torch.ones(8))
        loss = torch.nn.functional.cross_entropy(logits, torch.from_numpy(answer[:, 0]))
        loss.backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
        assert model.embedding.weight.grad.abs().sum() > 0


def test_unseen_nonlinear_comparator_not_silently_claimed():
    ex, start, chain, _, _ = generate(
        np.random.default_rng(5), 64, 4, "nonlinear",
    )
    _, valid = analytic(ex, start, chain)
    assert not valid.any()
