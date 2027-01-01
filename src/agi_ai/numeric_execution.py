"""Opt-in numeric execution after active evidence selection."""
from collections.abc import Callable
from dataclasses import dataclass

from agi_ai.active_mapping import ActiveSelection, select_active_mapping
from agi_ai.family_certificate import FamilyCertificate
from agi_ai.mapping_verification import Verification, verify_mapping
from agi_ai.numeric_cognition import Candidate, Observation, Query
from agi_ai.sequential_evidence import Calibration
from agi_ai.successor_certificate import certify_successor


@dataclass(frozen=True, slots=True)
class NumericExecution:
    output: tuple[bytes, int] | None
    selection: ActiveSelection
    verification: Verification | None = None
    certificate: FamilyCertificate | None = None


def execute_with_evidence(
    op: str,
    left: bytes,
    right: bytes,
    candidates: tuple[Candidate, ...],
    queries: tuple[Query, ...],
    observe: Callable[[Query], Observation],
    calibration: Calibration,
    *,
    budget: int = 4096,
    alpha: float = 0.008,
    verification_queries: tuple[Query, ...] = (),
    certify_singleton: bool = False,
) -> NumericExecution:
    """Execute only after selecting a mapping; otherwise return no output.

    Candidate generation and independent calibration are supplied by the caller.
    The budget counts response calls and excludes calibration.
    """
    if op not in ("+", "-") or not left or len(left) != len(right):
        raise ValueError("operation requires equal, nonempty digit strings")
    if candidates:
        symbols = candidates[0].mapping.symbols
        if any(symbol not in symbols for symbol in left + right):
            raise ValueError("input contains a symbol outside the candidate alphabet")
        if any(q.left not in symbols or q.right not in symbols for q in queries):
            raise ValueError("probe contains a symbol outside the candidate alphabet")
    if len({c.mapping for c in candidates}) == 1 and certify_singleton:
        mapping = candidates[0].mapping
        certificate = certify_successor(mapping, observe, calibration, budget=budget, alpha=alpha)
        selected = mapping if certificate.accepted else None
        selection = ActiveSelection(selected, (), 0, certificate.reason)
        output = None if selected is None else selected.execute(op, left, right)
        return NumericExecution(output, selection, certificate=certificate)
    if len({c.mapping for c in candidates}) == 1 and verification_queries:
        mapping = candidates[0].mapping
        verification = verify_mapping(
            mapping, verification_queries, observe, calibration, budget=budget, alpha=alpha
        )
        selected = mapping if verification.accepted else None
        selection = ActiveSelection(selected, (), 0, verification.reason)
        output = None if selected is None else selected.execute(op, left, right)
        return NumericExecution(output, selection, verification)
    selection = select_active_mapping(
        candidates, queries, observe, calibration, budget=budget, alpha=alpha
    )
    output = None if selection.mapping is None else selection.mapping.execute(op, left, right)
    return NumericExecution(output, selection)
