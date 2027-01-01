"""Linear-size identifying queries for the numeric bijection family."""
from collections.abc import Callable
from math import factorial

from agi_ai.family_certificate import FamilyCertificate
from agi_ai.mapping_verification import verify_mapping
from agi_ai.numeric_cognition import Mapping, Observation, Query
from agi_ai.sequential_evidence import Calibration


def successor_queries(proposal: Mapping) -> tuple[Query, ...]:
    """Ask for every symbol plus the proposed unit, including carry.

    Within bijections, matching all answers fixes the unit: the number of
    carries equals its numeric value and the proposal has one carry. With
    unit=1 the answers define the successor cycle. Its carry edge anchors
    the highest digit, fixing every coordinate by walking the cycle.
    """
    ordered = sorted(zip(proposal.values, proposal.symbols, strict=True))
    unit = ordered[1][1]
    # Probe the carry edge first, then the remaining edges.
    symbols = [ordered[-1][1], *(symbol for _, symbol in ordered[:-1])]
    return tuple(Query("+", symbol, unit, 0) for symbol in symbols)


def certify_successor(
    proposal: Mapping,
    observe: Callable[[Query], Observation],
    calibration: Calibration,
    *,
    budget: int = 4096,
    alpha: float = 0.008,
) -> FamilyCertificate:
    """Certify within the supplied bijection family without enumerating it.

    The identifying argument requires correct arithmetic, a bijective
    alphabet and trustworthy carry labels. The evidence test additionally
    requires the calibrated independent binary match-noise assumption.
    """
    queries = successor_queries(proposal)
    probes: list[Query] = []

    def tracked(query: Query) -> Observation:
        if not probes or probes[-1] != query:
            probes.append(query)
        return observe(query)

    result = verify_mapping(proposal, queries, tracked, calibration, budget=budget,
                            alpha=alpha, min_checks=len(queries))
    return FamilyCertificate(
        result.accepted, factorial(len(proposal.symbols)), 1, tuple(probes),
        result.observations, "certified_successor" if result.accepted else result.reason,
    )
