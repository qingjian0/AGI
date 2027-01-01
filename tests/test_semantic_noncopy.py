import random

import pytest

torch = pytest.importorskip("torch")

from experiments.semantic_noncopy.run import APIS, NumericSequence, encode, panel


def test_noncopy_pairs_and_disjoint():
    for name in APIS:
        test = panel(name, random.Random(1), 2)
        train = panel(name, random.Random(2), 2, {r.prompt() for r in test})
        assert not {r.prompt() for r in test}.intersection(r.prompt() for r in train)
        for a, b in zip(test[::2], test[1::2]):
            assert sorted(a.prompt()) == sorted(b.prompt())
            assert a.answer() != b.answer()
            assert all(set(r.answer()) & (set(b"0123456789") - set(r.prompt())) for r in (a, b))


def test_prefix_scalar_cannot_read_future_answers():
    rows = panel("mul", random.Random(7), 2)
    batch = encode(rows)
    model = NumericSequence(width=8).double()
    batch = (*batch[:-1], batch[-1].double())
    estimate = model.supervised(batch)[-1]
    x, y, obs, mask, idx, target = batch
    x = x.clone()
    for row, position in enumerate(idx):
        x[row, position+1:] = 255
    new_estimate = model.supervised((x, y, obs, mask, idx, target))[-1]
    assert torch.allclose(estimate, new_estimate, atol=1e-12, rtol=1e-12)
    model.supervised(batch)[1].backward()
    assert model.core.embedding.weight.grad.abs().sum() > 0
