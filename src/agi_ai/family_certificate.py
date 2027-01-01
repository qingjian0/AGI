"""Bounded behavioral certification within the supplied numeric mapping family."""
from collections.abc import Callable
from dataclasses import dataclass
from itertools import permutations, product
from math import factorial

from agi_ai.numeric_cognition import Mapping, Observation, Query
from agi_ai.sequential_evidence import Calibration, decide


@dataclass(frozen=True, slots=True)
class FamilyCertificate:
    accepted: bool
    family_size: int
    equivalent: int
    probes: tuple[Query, ...]
    observations: int
    reason: str


def certify_mapping(
    proposal: Mapping,
    observe: Callable[[Query], Observation],
    calibration: Calibration,
    *,
    budget: int = 4096,
    alpha: float = 0.008,
    max_mappings: int = 720,
) -> FamilyCertificate:
    """Distinguish a proposal from all bijections on the same alphabet.

    Certification covers the supplied +/- family on all one-digit queries.
    It assumes the true behavior belongs to that family and fresh response
    match votes satisfy the calibrated independent noise bound.
    """
    if budget < 1 or not 0 < alpha < 1 or max_mappings < 1:
        raise ValueError("invalid certification budget")
    size = len(proposal.symbols)
    family_size = factorial(size)
    if family_size > max_mappings:
        return FamilyCertificate(False, family_size, 0, (), 0, "family_budget_exceeded")
    queries = tuple(Query(op, a, b, carry) for op, a, b, carry in
                    product("+-", proposal.symbols, proposal.symbols, range(2)))
    expected = tuple(proposal.predict(q) for q in queries)
    masks = [0] * len(queries)
    equivalent = 0
    for index, values in enumerate(permutations(range(size))):
        alternative = Mapping(proposal.symbols, values)
        differs = False
        for i, query in enumerate(queries):
            if alternative.predict(query) != expected[i]:
                masks[i] |= 1 << index
                differs = True
        equivalent += not differs
    remaining = 0
    for mask in masks:
        remaining |= mask
    probes: list[Query] = []
    count = 0
    while remaining:
        if count >= budget:
            return FamilyCertificate(False, family_size, equivalent, tuple(probes),
                                     count, "budget_exhausted")
        index = max(range(len(masks)), key=lambda i: (masks[i] & remaining).bit_count())
        q, answer = queries[index], expected[index]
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
        probes.append(q)
        if invalid or result.bit is None or not result.bit:
            reason = ("invalid_response" if invalid else "insufficient_evidence"
                      if result.bit is None else "contradiction")
            return FamilyCertificate(False, family_size, equivalent, tuple(probes), count, reason)
        remaining &= ~masks[index]
    return FamilyCertificate(True, family_size, equivalent, tuple(probes), count,
                             "certified_within_family")
