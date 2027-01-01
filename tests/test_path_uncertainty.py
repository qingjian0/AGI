import pytest

from agi_ai.path_uncertainty import allocate, posterior, update, walk


def test_posterior_path_probability():
    p = posterior([1] * 9, .8, 5)
    assert p[1] == .8
    assert sum(p) == pytest.approx(1)
    result = walk([1, 2, 2], [.8, .9, .95], 0)
    assert result.answer == (2, 2)
    assert result.confidence == pytest.approx(.8*.9*.95)
    assert walk([1, 0], [.9, .9], 0).answer is None


def test_audit_bayesian_and_repeated_budget():
    p = update([.7, .3], 1, .1)
    assert p[1] == pytest.approx(.27/.34)
    path, calls = allocate([[.2, .8], [.1, .9]], 0, lambda k: 1, 3, .02)
    assert path.answer == (1, 1)
    assert len(calls) == 3


def test_invalid_family():
    with pytest.raises(ValueError):
        posterior([0, 1, 2], .8, 5)
