import importlib

import pytest

np = pytest.importorskip("numpy")
m = importlib.import_module("agi_ai.drift_anchors")


def test_transition_and_update():
    p = m.initial(.3, .1)
    k = m.transition(.18, .12)
    assert np.allclose(k.sum(1), 1)
    j = m.predict(p, k)
    assert np.isclose(m.change_probability(j), .18)
    assert np.isclose(m.update(j, True, True, .12).sum(), 1)
    assert m.source_probability(m.update(j, True, True, .12)) > m.source_probability(j)


def test_unidentifiable_without_audits():
    j = m.predict(m.initial(.5, .5), m.transition(.2, .2))
    for _ in range(20):
        j = m.update(j, True, False, .12)
    assert np.isclose(m.source_probability(j), .5)
    assert np.isclose(m.information_gain(j, np.array([.9, .95]), False, .12), 0)
    assert m.information_gain(j, np.array([.9, .95]), True, .12) > 0


def test_known_flip_detected():
    j = m.predict(m.initial(0, 0), m.transition(.2, .2))
    for _ in range(8):
        j = m.update(j, True, True, .12)
    assert m.change_probability(j) > .999
