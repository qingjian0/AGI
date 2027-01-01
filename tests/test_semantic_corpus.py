from collections import Counter

import pytest

from agi_ai.semantic_corpus import (
    HELD_FAMILIES,
    TRAIN_FAMILIES,
    group,
    make_groups,
    source_manifest,
)


def test_real_documentation_sources_disjoint_and_outcomes():
    import random

    assert {x.source for x in TRAIN_FAMILIES.values()}.isdisjoint(
        x.source for x in HELD_FAMILIES.values()
    )
    for name in TRAIN_FAMILIES | HELD_FAMILIES:
        a, b, c, d = group(name, random.Random(42))
        assert [x.answer for x in (a, b, c, d)] == [b"0", b"1", b"1", b"0"]
        assert Counter(a.prompt) == Counter(b.prompt)
        assert Counter(c.prompt) == Counter(d.prompt)
        assert a.observation == b.observation != c.observation == d.observation
    assert len(source_manifest()["families"]) == 10


def test_disjoint_prompt_samples_and_determinism():
    early = make_groups("train", 34, 4)
    forbidden = {x.prompt for g in early for x in g}
    later = make_groups("train", 34, 4, forbidden=forbidden)
    assert early == make_groups("train", 34, 4)
    assert not forbidden.intersection(x.prompt for g in later for x in g)
    assert len(forbidden) == 7 * 4 * 4


def test_model_sees_prompt_only():
    torch = pytest.importorskip("torch")
    from agi_ai.semantic_corpus import batch, logits_at_answer
    from agi_ai.unified_sequence import UnifiedSequence

    rows = make_groups("held", 42, 1)[0]
    x, valid, y = batch(rows)
    assert bytes(x[0, valid[0]].tolist()) == rows[0].prompt
    assert y.tolist() == [48, 49, 49, 48]
    model = UnifiedSequence(width=8)
    result, labels = logits_at_answer(model, rows)
    assert result.shape == (4, 256)
    torch.testing.assert_close(labels, y)
