"""Verification should not silently disappear after selection."""
import itertools

from agi_ai.numeric_cognition import Candidate, Mapping, Observation, Query
from agi_ai.numeric_execution import execute_with_evidence
from agi_ai.sequential_evidence import Calibration


def fixture():
    truth = Mapping(b"012", (0, 1, 2))
    other = Mapping(b"012", (1, 0, 2))
    candidates = tuple(Candidate(m, 1, 1) for m in (truth, other))
    queries = tuple(Query(op, a, b, c) for op, a, b, c in
                    itertools.product("+-", b"012", b"012", range(2)))
    # One differentiating query suffices to select between two mappings.
    selection_query = next(q for q in queries if truth.predict(q) != other.predict(q))
    held = tuple(q for q in queries if q != selection_query)
    return truth, other, candidates, selection_query, held


def test_verifies_selected_mapping_and_counts_budget():
    truth, _, candidates, query, held = fixture()
    calls = []

    def observe(q):
        calls.append(q)
        return Observation(q, *truth.predict(q))

    result = execute_with_evidence("+", b"01", b"12", candidates, (query,),
                                   observe, Calibration(.2, 128),
                                   verification_queries=held, budget=1000)
    assert result.output == truth.execute("+", b"01", b"12")
    assert result.verification is not None and result.verification.accepted
    assert len(calls) == result.selection.observations + result.verification.observations
    assert len(calls) <= 1000


def test_rejects_post_selection_contradiction():
    truth, other, candidates, query, held = fixture()

    def observe(q):
        # Correct selection response, inconsistent held-out behavior.
        return Observation(q, *(truth if q == query else other).predict(q))

    result = execute_with_evidence("+", b"01", b"12", candidates, (query,),
                                   observe, Calibration(.2, 128),
                                   verification_queries=held)
    assert result.output is None
    assert result.selection.mapping is None
    assert result.verification is not None
    assert result.verification.reason == "contradiction"


def test_certificate_after_selection_and_remaining_budget():
    truth, _, candidates, query, _ = fixture()
    calls = []

    def observe(q):
        calls.append(q)
        return Observation(q, *truth.predict(q))

    result = execute_with_evidence("+", b"01", b"12", candidates, (query,),
                                   observe, Calibration(.2, 128), certify_singleton=True)
    assert result.certificate is not None and result.certificate.accepted
    assert result.selection.mapping == truth
    assert len(calls) == result.selection.observations + result.certificate.observations
    calls.clear()
    budget = result.selection.observations
    rejected = execute_with_evidence("+", b"01", b"12", candidates, (query,),
                                     observe, Calibration(.2, 128),
                                     certify_singleton=True, budget=budget)
    assert rejected.output is None
    assert rejected.selection.reason == "budget_exhausted"
    assert len(calls) == budget


def test_core_doubling_discovery_is_opt_in():
    import pytest
    torch = pytest.importorskip("torch")
    from agi_ai.core import Core

    model = Core(8)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    truth = Mapping(b"01234567", (3, 1, 2, 5, 0, 4, 7, 6))

    def observe(q):
        return Observation(q, *truth.predict(q))

    result = model.discover_numeric(truth.symbols, observe, Calibration(0, 0),
                                    strategy="doubling")
    assert result.mapping == truth
    assert result.unique_queries <= 2 * len(truth.symbols) - 1
    assert all(torch.equal(value, before[name]) for name, value in model.state_dict().items())
    with pytest.raises(ValueError):
        model.discover_numeric(truth.symbols, observe, Calibration(0, 0), strategy="unknown")
