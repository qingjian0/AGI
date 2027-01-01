import random
from collections import Counter

import pytest

from agi_ai.behavior_learning import (
    HELD,
    TRAIN,
    encode,
    evaluation_panel,
    pairs,
    prompt,
    training_batch,
)


def test_behavior_families_and_pairs_separated():
    assert not {x.split(".")[0] for x in TRAIN} & {x.split(".")[0] for x in HELD}
    for f in TRAIN | HELD:
        for a, b in pairs(f, random.Random(9), 12):
            assert a.call != b.call
            assert a.answer != b.answer
            assert Counter(a.call) == Counter(b.call)


def test_support_and_training_exclude_test_queries():
    panel, forbidden = evaluation_panel(TRAIN | HELD, 101, 10)
    for pairs_ in panel.values():
        for (a, supp), (b, same) in pairs_:
            assert supp == same
            assert not any(x.call in forbidden for x in supp)
            assert prompt(a, supp, ordered=False) == prompt(b, supp, ordered=False)
    rng = random.Random(2)
    for _ in range(30):
        for case, supp in training_batch(rng, 8, forbidden):
            assert case.call not in forbidden
            assert all(x.call not in forbidden and x.call != case.call for x in supp)


def test_encode_aligned_answer_mask():
    pytest.importorskip("torch")
    rows = training_batch(random.Random(7), 8, set())
    x, y, observed, target = encode(rows)
    assert x.shape == y.shape == target.shape == observed.shape
    assert not (target & ~observed).any()
    for i, (case, support) in enumerate(rows):
        assert bytes(y[i, target[i]].tolist()) == case.answer
        assert bytes(x[i, :len(prompt(case, support))].tolist()) == prompt(case, support)


def test_manifest_has_distinct_python_sources():
    from agi_ai.behavior_learning import source_manifest
    sources = source_manifest()["functions"]
    for family in TRAIN | HELD:
        assert len(sources[family]["docstring_sha256"]) == 64
    assert sources["statistics.mode"]["python_source_sha256"] != sources["heapq.nsmallest"]["python_source_sha256"]
