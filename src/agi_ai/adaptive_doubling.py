"""Anytime noisy-response decoder for conditional arithmetic discovery.

Assumes a stationary deterministic arithmetic oracle, with conditional
probability of an exact response error at most a supplied bound u < 1/2.
"""
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from math import ceil, log

from agi_ai.doubling_discovery import discover_by_doubling
from agi_ai.numeric_cognition import Mapping, Observation, Query
from agi_ai.sequential_evidence import Calibration


@dataclass(frozen=True, slots=True)
class AdaptiveDiscovery:
    mapping: Mapping | None
    unique_queries: int
    observations: int
    boundary: int
    max_repetitions: int
    reason: str


class _Abstain(Exception):
    pass


def discover_adaptive(
    symbols: bytes, observe: Callable[[Query], Observation], calibration: Calibration,
    *, budget: int = 4096, alpha: float = .008,
) -> AdaptiveDiscovery:
    """Use a repeat-until-confidence oracle inside the deterministic decoder.

    An answer is accepted when its count exceeds all other counts combined
    by h. If that answer is false, the true answer's signed count has hit
    -h; under the stated bound the probability is at most (u/(1-u))**h,
    simultaneously over all stopping times and all wrong answer categories.
    A union bound covers the 2*n-1 adaptively selected distinct queries.
    No commitment is made if the total response budget is exhausted.
    """
    n = len(symbols)
    if n < 2 or len(set(symbols)) != n or budget < 1 or not 0 < alpha < 1:
        raise ValueError("invalid alphabet or budget")
    u = calibration.upper_noise
    if u is None:
        return AdaptiveDiscovery(None, 0, 0, 0, 0, "uncalibrated")
    if not 0 <= u < .5:
        raise ValueError("invalid noise bound")
    h = 1 if u == 0 else ceil(log((2*n-1)/alpha) / (log(1-u)-log(u)))
    calls = completed = max_reps = 0

    def denoise(q: Query) -> Observation:
        nonlocal calls, completed, max_reps
        votes: Counter[tuple[int, int]] = Counter()
        reps = 0
        while calls < budget:
            ans = observe(q)
            calls += 1
            reps += 1
            max_reps = max(max_reps, reps)
            if ans.query != q or ans.result not in symbols:
                raise _Abstain("invalid_response")
            key = ans.result, ans.carry
            votes[key] += 1
            # Only the newly observed category can cross the upper boundary.
            if 2*votes[key]-reps >= h:
                completed += 1
                return ans
        raise _Abstain("budget_exhausted")

    try:
        # The outer decoder sees only certified atomic responses and requests
        # each distinct query once; actual oracle calls are counted above.
        result = discover_by_doubling(symbols, denoise, Calibration(0, 0),
                                      budget=2*n-1, alpha=alpha)
    except _Abstain as failure:
        return AdaptiveDiscovery(None, completed, calls, h, max_reps, str(failure))
    return AdaptiveDiscovery(result.mapping, completed, calls, h, max_reps, result.reason)
