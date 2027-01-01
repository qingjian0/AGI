"""Opt-in numeric execution after active evidence selection."""
from collections.abc import Callable
from dataclasses import dataclass

from agi_ai.active_mapping import ActiveSelection, select_active_mapping
from agi_ai.numeric_cognition import Candidate, Observation, Query
from agi_ai.sequential_evidence import Calibration


@dataclass(frozen=True, slots=True)
class NumericExecution:
    output: tuple[bytes, int] | None
    selection: ActiveSelection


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
    selection = select_active_mapping(
        candidates, queries, observe, calibration, budget=budget, alpha=alpha
    )
    output = None if selection.mapping is None else selection.mapping.execute(op, left, right)
    return NumericExecution(output, selection)
