"""Independent, bounded checks for a proposed numeric mapping."""
from collections.abc import Callable
from dataclasses import dataclass

from agi_ai.numeric_cognition import Mapping, Observation, Query
from agi_ai.sequential_evidence import Calibration, decide


@dataclass(frozen=True, slots=True)
class Verification:
    accepted: bool
    checked: int
    observations: int
    reason: str


def verify_mapping(
    mapping: Mapping,
    queries: tuple[Query, ...],
    observe: Callable[[Query], Observation],
    calibration: Calibration,
    *,
    budget: int = 4096,
    alpha: float = 0.008,
    min_checks: int = 8,
) -> Verification:
    """Check all supplied held-out queries before accepting a mapping.

    Queries must be independently selected from the intended workload and
    responses must satisfy the calibrated binary match/no-match noise model.
    Acceptance covers the tested queries only. It does not prove the mapping.
    """
    if budget < 1 or min_checks < 1 or not 0 < alpha < 1:
        raise ValueError("invalid verification budget")
    if len(set(queries)) != len(queries) or len(queries) < min_checks:
        return Verification(False, 0, 0, "insufficient_queries")
    expected = tuple(mapping.predict(q) for q in queries)
    count = checked = 0
    for q, answer in zip(queries, expected, strict=True):
        if count >= budget:
            return Verification(False, checked, count, "budget_exhausted")
        invalid = False

        def votes(q=q, answer=answer):
            nonlocal count, invalid
            while count < budget:
                response = observe(q)
                count += 1
                if response.query != q:
                    invalid = True
                    return
                yield (response.result, response.carry) == answer

        result = decide(votes(), calibration, decisions=len(queries), alpha=alpha,
                        budget=budget - count)
        if invalid:
            return Verification(False, checked, count, "invalid_response")
        if result.bit is None:
            return Verification(False, checked, count, "insufficient_evidence")
        checked += 1
        if not result.bit:
            return Verification(False, checked, count, "contradiction")
    return Verification(True, checked, count, "verified_on_queries")
