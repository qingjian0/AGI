"""Discover a numeric bijection from an addition oracle without candidates."""
from collections.abc import Callable
from dataclasses import dataclass
from math import ceil, gcd, log

from agi_ai.numeric_cognition import Mapping, Observation, Query
from agi_ai.sequential_evidence import Calibration
from agi_ai.successor_certificate import successor_queries


@dataclass(frozen=True, slots=True)
class Discovery:
    mapping: Mapping | None
    unique_queries: int
    observations: int
    repetitions: int
    reason: str


def discover_mapping(
    symbols: bytes,
    observe: Callable[[Query], Observation],
    calibration: Calibration,
    *,
    budget: int = 4096,
    alpha: float = 0.008,
) -> Discovery:
    """Recover coordinates from additive cycles within a supplied bijection family.

    The oracle must implement modular addition with carry on the alphabet.
    Independent exact-response errors must have probability at most the
    calibrated upper bound. A successful result is conditional on this family.
    """
    n = len(symbols)
    if n < 2 or len(set(symbols)) != n or budget < 1 or not 0 < alpha < 1:
        raise ValueError("invalid alphabet or budget")
    u = calibration.upper_noise
    if u is None:
        return Discovery(None, 0, 0, 0, "uncalibrated")
    if not 0 <= u < .5:
        raise ValueError("invalid noise bound")
    # Union bound across all n^2 possible addition queries.
    repeats = 1 if u == 0 else ceil(log(n * n / alpha) / (2 * (.5 - u)**2))
    repeats += int(repeats % 2 == 0)
    cache: dict[Query, Observation] = {}
    calls = 0
    failure = ""

    def ask(a: int, b: int) -> Observation | None:
        nonlocal calls, failure
        q = Query("+", a, b, 0)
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

    zero = None
    for symbol in symbols:
        answer = ask(symbol, symbol)
        if answer is None:
            return finish(None, failure)
        if answer.result == symbol and answer.carry == 0:
            zero = symbol
            break
    if zero is None:
        return finish(None, "no_zero")

    for generator in symbols:
        if generator == zero:
            continue
        path = [zero]
        carries: list[int] = []
        current = zero
        for _ in range(n):
            answer = ask(current, generator)
            if answer is None:
                return finish(None, failure)
            carries.append(answer.carry)
            current = answer.result
            if current == zero:
                break
            if current in path:
                break
            path.append(current)
        if current != zero or len(path) != n:
            continue
        step = sum(carries)
        if not 0 < step < n or gcd(step, n) != 1:
            continue
        coordinates = {symbol: (i * step) % n for i, symbol in enumerate(path)}
        if any(carry != int(coordinates[symbol] + step >= n)
               for symbol, carry in zip(path, carries, strict=True)):
            continue
        proposal = Mapping(symbols, tuple(coordinates[s] for s in symbols))
        # Check the identifying successor queries even when the generator
        # found above is not the numeric unit.
        for q in successor_queries(proposal):
            answer = ask(q.left, q.right)
            if answer is None:
                return finish(None, failure)
            if (answer.result, answer.carry) != proposal.predict(q):
                return finish(None, "inconsistent_cycle")
        return finish(proposal, "discovered_within_family")
    return finish(None, "no_generator")
