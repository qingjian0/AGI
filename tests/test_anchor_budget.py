import importlib

import pytest

np = pytest.importorskip("numpy")
anchor = importlib.import_module("agi_ai.anchor_budget")
choose = anchor.choose
information_gain = anchor.information_gain
target_probability = anchor.target_probability


def test_orientation_nonidentifiability():
    raw = np.array([.001, .999])
    assert np.allclose(target_probability(raw, np.array([.5,.5])), .5)
    assert np.allclose(target_probability(raw, np.array([1.,1.])), 1-raw)


def test_anchor_informs_group_and_respects_cost():
    raw = np.full((2, 1, 8), 10.)
    flip = np.zeros((2, 1))
    ballot, anchor = information_gain(raw, flip, .12, .12)
    assert not ballot.any()  # unknown orientation: no marginal target gain
    assert (anchor > 2).all()
    g,t = choose(raw, flip, np.array([4,3]), private_noise=.12, anchor_noise=.12, anchor_cost=4)
    assert g.tolist() == [0,0]
    assert t[0] == -1 and t[1] >= 0


def test_invalid_rates():
    with pytest.raises(ValueError):
        information_gain(np.ones((1,1,1)), np.ones((1,1)), .5, .12)
