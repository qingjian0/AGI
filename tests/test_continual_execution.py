"""Regression tests for paired continual acquisition data contract."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("numpy")

from collections import Counter

from experiments.continual_execution.run import acquisition, encode, make_groups
from experiments.semantic_noncopy.run import NumericSequence


def test_commutative_counterfactual_groups():
    held = make_groups(7100, 4)
    excluded = {r[1] for g in held for r in g}
    train = make_groups(7100, 4, forbidden=excluded)
    assert not excluded.intersection(r[1] for g in train for r in g)
    for group in held + train:
        assert group[0][2] == group[1][2]
        assert group[2][2] == group[3][2]
        assert group[0][2] != group[2][2]
        assert Counter(group[0][1]) == Counter(group[2][1])
        for _,p,y,_,_ in group:
            assert set(y) & set(b"0123456789") - set(p)


def test_consistency_gradients_finite():
    torch.manual_seed(123)
    model=NumericSequence(width=8)
    nll,consistency = acquisition(model,encode(make_groups(7200,2)))
    assert consistency >= -1e-7
    (nll+consistency).backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
