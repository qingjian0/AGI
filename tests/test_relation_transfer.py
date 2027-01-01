import pytest

np = pytest.importorskip("numpy")
from agi_ai.relation_transfer import RelationLearner


def test_pair_and_composition_symmetry():
    m = RelationLearner(13)
    x = np.random.default_rng(1).integers(2, size=(8, 2, 2, 8))
    assert np.allclose(m.predict(x, True), m.predict(x[:, :, ::-1], True))
    assert np.allclose(m.predict(x, True), m.predict(x[:, ::-1], True))


def test_actual_gradient_updates_and_optimizer_reset():
    m = RelationLearner(13)
    x = np.random.default_rng(1).integers(2, size=(32, 2, 2, 8))
    y = np.random.default_rng(2).integers(2, size=32)
    before = [a.copy() for a in m.parameters]
    assert np.isfinite(m.step(x, y, True))
    assert any(not np.array_equal(a, b) for a, b in zip(before, m.parameters))
    m.reset_optimizer()
    assert m.steps == 0
    assert all(np.count_nonzero(z) == 0 for z in m.m + m.v)
