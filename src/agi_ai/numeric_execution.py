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
    If verification or certification is requested, the final singleton must
    pass the requested check even when it was reached by active selection.
    Selection and checking share budget and split alpha when both are needed.
    Verification responses must be fresh; the caller must justify their
    independence and representativeness.
    """
    if budget < 1 or not 0 < alpha < 1:
        raise ValueError("invalid execution budget")
    if op not in ("+", "-") or not left or len(left) != len(right):
        raise ValueError("operation requires equal, nonempty digit strings")
    if candidates:
        symbols = candidates[0].mapping.symbols
        if any(symbol not in symbols for symbol in left + right):
            raise ValueError("input contains a symbol outside the candidate alphabet")
        if any(q.left not in symbols or q.right not in symbols for q in (*queries, *verification_queries)):
            raise ValueError("probe contains a symbol outside the candidate alphabet")
    check_requested = certify_singleton or bool(verification_queries)
    if len({c.mapping for c in candidates}) == 1 and check_requested:
        selection = ActiveSelection(candidates[0].mapping, (), 0, "candidate")
        check_alpha = alpha
    else:
        check_alpha = alpha / 2 if check_requested else alpha
        selection = select_active_mapping(
            candidates, queries, observe, calibration, budget=budget, alpha=check_alpha
        )
    mapping = selection.mapping
    if mapping is None:
        return NumericExecution(None, selection)
    if check_requested:
        remaining = budget - selection.observations
        if remaining < 1:
            return NumericExecution(None, ActiveSelection(
                None, selection.probes, selection.observations, "budget_exhausted"
            ))
        if certify_singleton:
            certificate = certify_successor(mapping, observe, calibration,
                                            budget=remaining, alpha=check_alpha)
            selected = mapping if certificate.accepted else None
            checked = ActiveSelection(selected, selection.probes, selection.observations,
                                      certificate.reason)
            return NumericExecution(
                None if selected is None else selected.execute(op, left, right),
                checked, certificate=certificate,
            )
        verification = verify_mapping(
            mapping, verification_queries, observe, calibration,
            budget=remaining, alpha=check_alpha,
        )
        selected = mapping if verification.accepted else None
        checked = ActiveSelection(selected, selection.probes, selection.observations,
                                  verification.reason)
        return NumericExecution(
            None if selected is None else selected.execute(op, left, right),
            checked, verification,
        )
    return NumericExecution(mapping.execute(op, left, right), selection)
