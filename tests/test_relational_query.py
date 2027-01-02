import random

import pytest

torch = pytest.importorskip("torch")

from agi_ai.active_structure import Episode, layouts, sample
from agi_ai.unified_sequence import UnifiedSequence
from experiments.relational_query.run import scores


def test_tied_policy_uses_visible_keys_only():
    torch.manual_seed(9)
    model = UnifiedSequence(width=16)
    rows = [sample(random.Random(i), layouts("novel")) for i in range(24)]
    scale = torch.tensor(4.0, requires_grad=True)
    logits = scores(model, rows, "tied", scale)
    changed = [e.intervene() for e in rows]
    torch.testing.assert_close(logits, scores(model, changed, "tied", scale))
    assert logits.argmax(1).tolist() == [e.keys.index(e.goal) for e in rows]
    logits.square().mean().backward()
    assert scale.grad is not None
    assert model.embedding.weight.grad is not None


def test_prompt_contract():
    class Invalid:
        def prompt(self):
            return b"wrong"

    with pytest.raises(ValueError):
        scores(UnifiedSequence(), [Invalid()], "tied", torch.tensor(4.0))


def test_hidden_values_are_not_required_for_policy():
    episode = Episode(b"klmn", b"0123", ord("m"))
    assert episode.prompt() == episode.intervene().prompt()
