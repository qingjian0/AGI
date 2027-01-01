import pytest

np = pytest.importorskip("numpy")
from agi_ai.learned_composition import FIXED, CompositionLearner


def test_fixed_composition_truth_tables():
    m = CompositionLearner(13, fixed=True)
    p = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    for j in range(3):
        q, _, _ = m.composition(p, np.full(4, j))
        np.testing.assert_array_equal(q, FIXED[j])


def test_source_preserves_unknown_composition_and_target_updates():
    rng = np.random.default_rng(12)
    m = CompositionLearner(13)
    initial = m.parameters[-1].copy()
    pair = rng.integers(2, size=(32, 1, 2, 8)).astype(float)
    m.step(pair, rng.integers(2, size=32))
    np.testing.assert_array_equal(initial, m.parameters[-1])
    pair = rng.integers(2, size=(32, 2, 2, 8)).astype(float)
    ops = np.arange(32) % 3
    loss = m.step(pair, rng.integers(2, size=32), ops)
    assert np.isfinite(loss)
    assert not np.array_equal(initial, m.parameters[-1])
    q = m.predict(pair, ops)
    assert np.all((q >= 0) & (q <= 1))
