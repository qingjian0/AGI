import random
from collections import Counter

import pytest

from agi_ai.trajectory_learning import (
    HELD_APIS,
    HELD_COMBINATIONS,
    Pipeline,
    encode,
    make_panel,
    sample_pair,
)


@pytest.mark.parametrize("split", ["train", "seen", "composition", "api", "depth3"])
def test_order_counterfactual(split):
    rng = random.Random(19)
    for _ in range(20):
        p, q = sample_pair(rng, split)
        assert Counter(p.prompt()) == Counter(q.prompt())
        assert p.operations[:2] == q.operations[:2][::-1]
        assert p.answer() != q.answer()
        assert p.answer(True).endswith(b"\n")
        assert len(p.execute()) == (3 if split == "depth3" else 2)
        families = frozenset(n for n, _ in p.operations[:2])
        if split == "composition":
            assert families in HELD_COMBINATIONS
        if split == "api":
            assert families & HELD_APIS.keys()


def test_panel_disjoint_and_masks():
    torch = pytest.importorskip("torch")
    a, used = make_panel("seen", 19, 12)
    b, _ = make_panel("train", 19, 12, used)
    assert {p.prompt() for pair in a for p in pair}.isdisjoint(
        p.prompt() for pair in b for p in pair
    )
    rows = list(a[0])
    for trace in (False, True):
        x, y, observed, mask = encode(rows, trace)
        assert torch.all(mask <= observed)
        for i, p in enumerate(rows):
            assert bytes(x[i, :len(p.prompt(trace))].tolist()) == p.prompt(trace)
            assert bytes(y[i, mask[i]].tolist()) == p.answer(trace)
            assert int(mask[i].sum()) == len(p.answer(trace))


def test_safe_fixed_api():
    assert Pipeline(4, (("add", 2), ("mul", 3))).execute() == (6, 18)
    with pytest.raises(ValueError):
        Pipeline(4, (("eval", 2),)).execute()
    with pytest.raises(ValueError):
        Pipeline(4, (("add", -2),)).execute()
