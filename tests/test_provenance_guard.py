import itertools

import pytest

from agi_ai.provenance_guard import certify, false_tail


def test_duplicate_provenance_never_adds_certainty():
    first = certify([('g', 1)], k=0)
    repeated = certify([('g', 1)] * 100000, k=0)
    assert first == repeated
    assert first.answer is None


def test_exact_small_corruption_tail():
    # k=1 arbitrary wrong group and 4 independent honest Bernoulli errors.
    p = .2
    for required in range(1, 6):
        mass = sum(p**sum(xs)*(1-p)**(4-sum(xs))
                   for xs in itertools.product((0, 1), repeat=4) if sum(xs)+1 >= required)
        assert false_tail(5, required, 1, p) == pytest.approx(mass)


def test_abstention_and_prefix_alpha_spending():
    obs = [(i, 1) for i in range(6)]
    assert certify(obs, k=1, p=.12).answer == 1
    assert certify(obs, k=1, p=.12, max_looks=24).answer == 1
    assert certify(obs, k=6).answer is None
    with pytest.raises(ValueError):
        certify([(0, 2)])
