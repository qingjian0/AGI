"""Regression checks of binary carry discovery and conditional guarantees."""
from itertools import permutations
from random import Random

import pytest

from agi_ai.doubling_discovery import discover_by_doubling
from agi_ai.numeric_cognition import Mapping, Observation, Query
from agi_ai.sequential_evidence import Calibration


def test_small_permutations():
    for n in range(2, 7):
        for values in permutations(range(n)):
            truth = Mapping(bytes(range(n)), values)
            result = discover_by_doubling(
                truth.symbols, lambda q, t=truth: Observation(q, *t.predict(q)), Calibration(0, 0)
            )
            assert result.mapping == truth
            assert result.unique_queries == 2*n-1
            assert result.observations == 2*n-1


@pytest.mark.parametrize("n", [7, 10, 31, 63, 100, 251, 256])
def test_nondyadic_and_budget(n):
    vals = list(range(n))
    Random(72).shuffle(vals)
    truth = Mapping(bytes(range(n)), tuple(vals))

    def observe(q):
        return Observation(q, *truth.predict(q))

    assert discover_by_doubling(truth.symbols, observe, Calibration(0, 0),
                                budget=2*n-1).mapping == truth
    result = discover_by_doubling(truth.symbols, observe, Calibration(0, 0), budget=2*n-2)
    assert result.mapping is None and result.reason == "budget_exhausted"
    assert result.observations == 2*n-2


def test_inconsistent_and_out_of_family_counterexample():
    truth = Mapping(b"0123", (0, 1, 2, 3))
    bad = Query("+", ord("1"), ord("1"), 0)

    def broken(q):
        result, carry = truth.predict(q)
        return Observation(q, result, 1-carry if q == bad else carry)

    assert discover_by_doubling(truth.symbols, broken, Calibration(0, 0)).mapping is None
    unseen = Query("-", ord("2"), ord("1"), 1)

    def patched(q):
        result, carry = truth.predict(q)
        return Observation(q, result, 1-carry if q == unseen else carry)

    recovered = discover_by_doubling(truth.symbols, patched, Calibration(0, 0))
    assert recovered.mapping == truth
    assert recovered.mapping.predict(unseen) != (patched(unseen).result, patched(unseen).carry)


def test_uncalibrated_and_invalid():
    def never(q):
        raise AssertionError("unexpected query")

    assert discover_by_doubling(b"012", never, Calibration(None, 0)).reason == "uncalibrated"
    with pytest.raises(ValueError):
        discover_by_doubling(b"001", never, Calibration(0, 0))
    assert discover_by_doubling(
        b"012", lambda q: Observation(q, 255, 0), Calibration(0, 0)
    ).reason == "invalid_response"
