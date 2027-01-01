import random
from collections import Counter

import pytest

torch = pytest.importorskip("torch")

from agi_ai.unified_sequence import UnifiedSequence
from experiments.learned_abstraction.run import (
    HOLD,
    OPS,
    TRAIN_PAIRS,
    abstraction_batch,
    baseline,
    contrast,
    pack,
    panel,
    sample_pair,
)


def test_pair_and_splits():
    assert not set(HOLD) & set(TRAIN_PAIRS)
    for s in ("train", "seen", "composition", "syntax", "new_family"):
        a, b = sample_pair(random.Random(10), s)
        assert a.answer != b.answer
        assert Counter(a.prompt) == Counter(b.prompt)
        for c in (a, b):
            f, g = (OPS[i] for i in c.ops)
            x,y,z = c.value
            assert c.answer == f"{g(f(x,y),z)}\n".encode()
        assert a.ops == b.ops[::-1]
    used=set()
    p=panel(3,"train",8,used)
    assert len(used)==16
    q=panel(3,"train",8,used)
    assert not {c.prompt for v in p for c in v} & {c.prompt for v in q for c in v}


def test_aux_gradient_and_external_baseline():
    model=UnifiedSequence(width=8)
    data,labels=abstraction_batch(random.Random(1))
    value=contrast(model,data,labels)
    assert torch.isfinite(value)
    value.backward()
    assert model.embedding.weight.grad.abs().sum()>0
    p=sample_pair(random.Random(2),"composition")
    a,b=baseline(p)
    assert len(a)==len(b)==2
    x,y,o,m=pack([c.prompt for c in p],[c.answer for c in p])
    assert x.shape==y.shape==o.shape==m.shape
    assert int(m.sum())==sum(len(c.answer) for c in p)
