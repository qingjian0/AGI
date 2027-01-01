import random
from collections import Counter

import pytest

torch = pytest.importorskip("torch")
from agi_ai.latent_dynamics import (
    embedded_step,
    encode_interventions,
    imagined_rollout,
    intervention_pair,
)
from agi_ai.unified_sequence import UnifiedSequence


@pytest.mark.parametrize("memory", [True, False])
def test_embedded_step_one_hot_equivalence(memory):
    torch.manual_seed(8)
    model = UnifiedSequence(width=12, memory=memory).double()
    prefix = torch.randint(0, 256, (4, 13))
    ids = torch.randint(0, 256, (4, 1))
    _, state = model.advance(prefix)
    expected, t = model.advance(ids, state)
    logits, got = embedded_step(model, model.embedding(ids[:, 0]), state)
    torch.testing.assert_close(logits, expected[:, 0], rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(got.recurrent, t.recurrent, rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(got.context, t.context, rtol=1e-11, atol=1e-11)


def test_imagined_branch_independent_of_future_and_differentiable():
    torch.manual_seed(9)
    model = UnifiedSequence(width=8, memory=True)
    prefix = torch.randint(0, 256, (3, 9))
    future = torch.randint(0, 256, (3, 4))
    loss, logits, state = imagined_rollout(model, prefix, future)
    other, changed_logits, changed = imagined_rollout(model, prefix, (future + 1) % 256)
    torch.testing.assert_close(logits, changed_logits, rtol=0, atol=0)
    torch.testing.assert_close(state.context, changed.context, rtol=0, atol=0)
    assert not torch.equal(loss, other)
    loss.mean().backward()
    assert model.decoder.weight.grad.abs().sum() > 0
    assert model.recurrent.weight_hh_l0.grad.abs().sum() > 0


def test_interventions_equal_multiset_different_answer():
    pairs = [intervention_pair(random.Random(i), depth=6) for i in range(10)]
    for l, r in pairs:
        assert Counter(l.prompt) == Counter(r.prompt)
        assert l.answer != r.answer
    x, y = encode_interventions([case for pair in pairs for case in pair])
    assert x.shape[0] == 20 and y.shape == (20,)
    assert set(y.tolist()) <= set(b"0123456789")


def test_contrastive_margin_no_future_leak():
    torch.manual_seed(10)
    model = UnifiedSequence(width=8, memory=True)
    prefix = torch.randint(0, 256, (4, 9))
    future = torch.randint(0, 256, (4, 3))
    plain, logits, _ = imagined_rollout(model, prefix, future)
    contrasted, other_logits, _ = imagined_rollout(model, prefix, future, margin=.2)
    torch.testing.assert_close(logits, other_logits, rtol=0, atol=0)
    assert (contrasted >= plain - 1e-7).all()
    contrasted.mean().backward()
    assert model.decoder.weight.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        imagined_rollout(model, prefix, future, shuffled=True, margin=.2)
