"""Conditional anytime decoding: exact, noisy, budget, and invalid cases."""
from random import Random

import pytest

from agi_ai.adaptive_doubling import discover_adaptive
from agi_ai.numeric_cognition import Mapping, Observation
from agi_ai.sequential_evidence import Calibration


@pytest.mark.parametrize("n", [2, 3, 10, 31, 256])
def test_noiseless_and_budget(n):
    symbols = bytes(range(n))
    truth = Mapping(symbols, tuple(reversed(range(n))))

    def observe(q):
        return Observation(q, *truth.predict(q))

    exact = discover_adaptive(symbols, observe, Calibration(0, 0), budget=2*n-1)
    assert exact.mapping == truth
    assert exact.unique_queries == exact.observations == 2*n-1
    short = discover_adaptive(symbols, observe, Calibration(0, 0), budget=2*n-2)
    assert short.mapping is None
    assert short.reason == "budget_exhausted"
    assert short.observations == 2*n-2


def test_noisy_multiclass_and_counter():
    truth = Mapping(bytes(range(64)), tuple(reversed(range(64))))
    rng = Random(33)
    called = 0

    def observe(q):
        nonlocal called
        called += 1
        v, c = truth.predict(q)
        if rng.random() < .1:
            v = (v+rng.randrange(1, 64)) % 64
            c = rng.randrange(2)
        return Observation(q, v, c)

    actual = discover_adaptive(truth.symbols, observe, Calibration(.2, 0))
    assert actual.mapping == truth
    assert actual.observations == called <= 4096
    assert actual.boundary > 1


def test_uncalibrated_invalid_and_budget():
    def no_query(_):
        raise AssertionError("unexpected query")

    assert discover_adaptive(b"01", no_query, Calibration(None, 0)).reason == "uncalibrated"
    with pytest.raises(ValueError):
        discover_adaptive(b"01", no_query, Calibration(.5, 0))
    invalid = discover_adaptive(b"01", lambda q: Observation(q, 255, 0), Calibration(.2, 0))
    assert invalid.reason == "invalid_response"
    assert invalid.observations == 1 and invalid.mapping is None
    short = discover_adaptive(b"01", lambda q: Observation(q, q.left, 0),
                              Calibration(.2, 0), budget=1)
    assert short.reason == "budget_exhausted"
    assert short.observations == 1 and short.mapping is None
