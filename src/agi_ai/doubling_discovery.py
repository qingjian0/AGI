"""Conditional arithmetic coordinate recovery using binary carry expansion."""
from collections.abc import Callable
from math import ceil, log

from agi_ai.mapping_discovery import Discovery
from agi_ai.numeric_cognition import Mapping, Observation, Query
from agi_ai.sequential_evidence import Calibration
from agi_ai.successor_certificate import successor_queries


def discover_by_doubling(
    symbols: bytes, observe: Callable[[Query], Observation], calibration: Calibration,
    *, budget: int = 4096, alpha: float = .008,
) -> Discovery:
    """Learn bijective digit coordinates with at most 2n unique queries.

    For coordinate x, doubling gives x' = 2x - n*c, with binary carry c.
    k successive carries encode floor(2**k*x/n). For 2**k >= n this
    determines x uniquely. The oracle's arithmetic family and carry semantics
    are assumptions, not inferred knowledge. Fresh exact-response error events
    must be independent conditional on query history, with probability <= u.
    """
    n = len(symbols)
    if n < 2 or len(set(symbols)) != n or budget < 1 or not 0 < alpha < 1:
        raise ValueError("invalid alphabet or budget")
    u = calibration.upper_noise
    if u is None:
        return Discovery(None, 0, 0, 0, "uncalibrated")
    if not 0 <= u < .5:
        raise ValueError("invalid noise bound")
    repeats = 1 if u == 0 else ceil(log(2*n/alpha)/(2*(.5-u)**2))
    repeats += int(repeats % 2 == 0)
    cache: dict[Query, Observation] = {}
    calls = 0
    failure = ""

    def ask(q: Query) -> Observation | None:
        nonlocal calls, failure
        if q in cache:
            return cache[q]
        if calls + repeats > budget:
            failure = "budget_exhausted"
            return None
        counts: dict[tuple[int, int], int] = {}
        for _ in range(repeats):
            response = observe(q)
            calls += 1
            if response.query != q or response.result not in symbols:
                failure = "invalid_response"
                return None
            key = response.result, response.carry
            counts[key] = counts.get(key, 0) + 1
        value, count = max(counts.items(), key=lambda item: item[1])
        if count <= repeats // 2:
            failure = "no_majority"
            return None
        cache[q] = Observation(q, *value)
        return cache[q]

    def finish(mapping: Mapping | None, reason: str) -> Discovery:
        return Discovery(mapping, len(cache), calls, repeats, reason)

    # This phase requires exactly n distinct observations (each repeated).
    doubling = {}
    for symbol in symbols:
        response = ask(Query("+", symbol, symbol, 0))
        if response is None:
            return finish(None, failure)
        doubling[symbol] = response

    k = (n-1).bit_length()
    scale = 1 << k
    values = []
    for symbol in symbols:
        bits = 0
        current = symbol
        for _ in range(k):
            response = doubling[current]
            bits = 2*bits + response.carry
            current = response.result
        # ceil(n*bits/scale) recovers unique integer, if interval contains one.
        value = (n*bits + scale-1)//scale
        if not 0 <= value < n or scale*value//n != bits:
            return finish(None, "invalid_binary_coordinate")
        values.append(value)
    if sorted(values) != list(range(n)):
        return finish(None, "nonbijective_coordinates")
    proposal = Mapping(symbols, tuple(values))
    for q, observed in cache.items():
        if proposal.predict(q) != (observed.result, observed.carry):
            return finish(None, "inconsistent_doubling")
    # Includes one already-observed diagonal (unit + unit), so <= 2n-1.
    for q in successor_queries(proposal):
        response = ask(q)
        if response is None:
            return finish(None, failure)
        if proposal.predict(q) != (response.result, response.carry):
            return finish(None, "inconsistent_successor")
    return finish(proposal, "discovered_within_family")
