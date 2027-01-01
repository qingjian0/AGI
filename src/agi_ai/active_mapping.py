"""Opt-in active selection among numeric mappings using repeated evidence."""
from collections.abc import Callable
from dataclasses import dataclass

from agi_ai.numeric_cognition import Candidate, Mapping, Observation, Query
from agi_ai.sequential_evidence import Calibration, decide


@dataclass(frozen=True, slots=True)
class Probe:
    query: Query
    observations: int
    remaining: int


@dataclass(frozen=True, slots=True)
class ActiveSelection:
    mapping: Mapping | None
    probes: tuple[Probe, ...]
    observations: int
    reason: str


def select_active_mapping(
    candidates: tuple[Candidate, ...],
    queries: tuple[Query, ...],
    observe: Callable[[Query], Observation],
    calibration: Calibration,
    *,
    budget: int = 4096,
    alpha: float = 0.008,
) -> ActiveSelection:
    """Narrow candidates using balanced binary partitions and fresh responses.

    The true mapping must be in the candidate set. Each probe asks whether
    the response equals one chosen predicted outcome. These binary votes
    must have independent symmetric flips bounded by the calibration.
    Responses outside the predicted outcome set cause abstention.
    The observation budget excludes the separately reported calibration.
    """
    if budget < 1 or not 0 < alpha < 1:
        raise ValueError("invalid budget or alpha")
    pool = list(dict.fromkeys(c.mapping for c in candidates))
    if len(pool) < 2:
        return ActiveSelection(None, (), 0, "insufficient_candidates")
    if any(m.symbols != pool[0].symbols for m in pool):
        raise ValueError("candidate alphabets must match")
    # A noisy response can name an outcome from a previously eliminated
    # candidate. It still casts a negative vote for the chosen outcome.
    allowed_by_query = {q: {m.predict(q) for m in pool} for q in queries}
    probes: list[Probe] = []
    cost = 0
    max_decisions = len(pool) - 1
    while len(pool) > 1:
        if cost >= budget:
            return ActiveSelection(None, tuple(probes), cost, "budget_exhausted")
        best = None
        for query in queries:
            groups: dict[tuple[int, int], list[Mapping]] = {}
            for mapping in pool:
                groups.setdefault(mapping.predict(query), []).append(mapping)
            if len(groups) < 2:
                continue
            for value, matching in groups.items():
                other = [m for key, members in groups.items() if key != value for m in members]
                score = min(len(matching), len(other))
                if best is None or score > best[0]:
                    best = score, query, value, matching, other, allowed_by_query[query]
        if best is None:
            return ActiveSelection(None, tuple(probes), cost, "no_separator")
        _, query, first, matching, other, allowed = best
        used = 0
        invalid = False

        def votes(query=query, allowed=allowed, first=first, limit=budget - cost):
            nonlocal used, invalid
            while used < limit:
                response = observe(query)
                used += 1
                value = (response.result, response.carry)
                if response.query != query or value not in allowed:
                    invalid = True
                    return
                yield value == first

        result = decide(votes(), calibration, decisions=max_decisions,
                        alpha=alpha, budget=budget - cost)
        cost += used
        if invalid or result.bit is None:
            probes.append(Probe(query, used, len(pool)))
            reason = "invalid_response" if invalid else "insufficient_evidence"
            return ActiveSelection(None, tuple(probes), cost, reason)
        pool = matching if result.bit else other
        probes.append(Probe(query, used, len(pool)))
    return ActiveSelection(pool[0], tuple(probes), cost, "selected")
