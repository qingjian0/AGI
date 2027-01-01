"""Regression for the episode-conditioned nonlinear study."""

import importlib.util
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
from agi_ai.nonlinear_world import TransitionLearner

spec = importlib.util.spec_from_file_location(
    "nonlinear_world_study",
    Path(__file__).resolve().parents[1] / "experiments/nonlinear_world/run.py",
)
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


def test_paired_query_excluded_and_analytic_consistent():
    _rec, q, y, idx, labels, q2, _y2 = study.episodes(
        np.random.default_rng(5), 512, study.HOLD, True, paired=True
    )
    assert not (idx[:, :10] == idx[:, -1, None]).any()
    assert not (idx[:, :10] == q2[:, None]).any()
    assert ((q != study.BITS[q2]).sum(1) == 1).all()
    pred, valid = study.analytic(idx, labels, study.WIDE)
    assert valid.all()
    assert ((pred > 0) | (y == 0)).all()
    assert ((pred < 1) | (y == 1)).all()


@pytest.mark.parametrize("relational", [False, True])
def test_learner_updates_and_finite(relational):
    rec, q, y, *_ = study.episodes(np.random.default_rng(5), 64, study.TRAIN, None)
    model = TransitionLearner(3, relational)
    before = model.predict(rec, q)
    loss = model.step(rec, q, y)
    after = model.predict(rec, q)
    assert np.isfinite(loss)
    assert np.isfinite(after).all()
    assert not np.array_equal(before, after)


def test_relational_invariant_to_within_stage_order():
    rec, q, _, *_ = study.episodes(np.random.default_rng(5), 64, study.TRAIN, None)
    model = TransitionLearner(3, True)
    assert np.allclose(
        model.predict(rec, q), model.predict(rec[:, [3, 2, 1, 0, 9, 8, 7, 6, 5, 4]], q)
    )
