import pytest

torch = pytest.importorskip("torch")
from agi_ai.adaptive_cognition_training import CopySequence


def test_copy_causal_probabilities_and_gradients():
    torch.manual_seed(123)
    model = CopySequence(12).double()
    ids = torch.randint(0, 256, (2, 8))
    logits = model(ids)
    torch.testing.assert_close(logits.exp().sum(-1), torch.ones(2, 8, dtype=torch.float64))
    torch.testing.assert_close(logits[:, :5], model(ids[:, :5]))
    logits.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.copy_gate.weight.grad.abs().sum() > 0


def test_copy_holes_compact_and_no_copy_matches():
    model = CopySequence(8).double()
    ids = torch.tensor([[7, -1, 11, -1, 14], [-1, -1, -1, -1, -1]])
    mask = ids >= 0
    actual = model(ids, mask)
    compact = model(ids[:1, [0, 2, 4]])
    torch.testing.assert_close(actual[0, mask[0]], compact[0])
    assert (actual[~mask] == 0).all()
    torch.testing.assert_close(model(ids, mask, disable_copy=True), model.base(ids, mask))


def test_actual_api_counterfactual_and_target_mask():
    import random
    from collections import Counter

    from experiments.adaptive_cognition_training.run import FUNCTIONS, encode, pair, prompt, support

    rng = random.Random(91)
    for family in FUNCTIONS:
        a, b = pair(family, rng, long=True)
        assert a.call != b.call and a.result != b.result
        assert Counter(a.call) == Counter(b.call)
        s = support(family, rng, {a.call, b.call})
        pa, pb = prompt(a, s), prompt(b, s)
        assert Counter(pa) == Counter(pb)
        x, y, m, t = encode([(a, s), (b, s)])
        assert t.sum(1).tolist() == [len(a.result), len(b.result)]
        assert bytes(y[0, t[0]].tolist()) == a.result
        assert bytes(x[0, :len(pa)].tolist()) == pa
        assert (t <= m).all()
