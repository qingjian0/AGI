"""Verify actual-prefix labels and prompt-only paired evaluation."""
import random
from collections import Counter

import pytest

pytest.importorskip("torch")

from agi_ai.trajectory_learning import Pipeline
from experiments.observed_execution.run import batch, boundary, noncopy, panel, state_label


def test_prefix_boundary_uses_first_real_state():
    p = Pipeline(4, (("mul", 3), ("sub", 5)))
    q = Pipeline(4, (("mul", 3), ("add", 3)))
    assert p.prompt()[:boundary(p)+1] == b"4|mul(3)"
    assert state_label(p) == state_label(q) == 204
    assert p.answer() != q.answer()
    x, _y, observed, targets, pos, labels = batch([p,q])
    assert x[0,pos[0]] == ord(")")
    assert observed[0,pos[0]] and not targets[0,pos[0]]
    assert labels.tolist() == [204,204]


def test_noncopy_pairs_split_disjoint():
    seen=set()
    rows=panel("seen",8,random.Random(12345),seen)
    other=panel("composition",8,random.Random(789),seen)
    assert len(seen)==32
    for p,q in zip(rows[::2]+other[::2],rows[1::2]+other[1::2],strict=True):
        assert p.answer()!=q.answer()
        assert Counter(p.prompt())==Counter(q.prompt())
        assert noncopy(p) and noncopy(q)


def test_auxiliary_logits_cannot_see_future_calls():
    import torch

    from agi_ai.unified_sequence import UnifiedSequence

    torch.manual_seed(123)
    model = UnifiedSequence(width=8)
    p=Pipeline(4,(("mul",3),("sub",5)))
    q=Pipeline(4,(("mul",3),("add",3)))
    x, _y, mask, _target, pos, _labels=batch([p,q])
    with torch.no_grad():
        logits=model(x,mask=mask)
    assert torch.allclose(logits[0,pos[0]],logits[1,pos[1]],atol=1e-6)
