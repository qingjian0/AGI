"""Opt-in sequential binary evidence under stationary independent symmetric flips.

Calibration pairs must observe the same latent bit twice with independent
flips. The unknown flip rate must be below 1/2. These are external assumptions.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from math import ceil, log, sqrt

from agi_ai.numeric_cognition import Mapping, Observation, Query


@dataclass(frozen=True, slots=True)
class Calibration:
    upper_noise: float | None
    pairs: int


@dataclass(frozen=True, slots=True)
class Decision:
    bit: bool | None
    observations: int


def calibrate(
    pairs: Iterable[tuple[bool, bool]],
    *,
    checkpoints: tuple[int, ...] = (128, 256, 512, 1024, 2048, 4096, 8192),
    alpha: float = 0.002,
    max_noise: float = 0.4,
) -> Calibration:
    """Use Hoeffding bounds with alpha spending across predeclared looks.

    Return no bound when the calibration budget cannot establish max_noise.
    Each pair must use fresh independent observations of a common bit.
    """
    if (not checkpoints or any(type(n) is not int or n < 1 for n in checkpoints)
            or tuple(sorted(set(checkpoints))) != checkpoints):
        raise ValueError("checkpoints must be strictly increasing positive integers")
    if not 0 < alpha < 1 or not 0 < max_noise < 0.5:
        raise ValueError("invalid confidence or noise limit")
    disagreements = n = 0
    stream = iter(pairs)
    for look, limit in enumerate(checkpoints, 1):
        while n < limit:
            try:
                a, b = next(stream)
            except StopIteration:
                return Calibration(None, n)
            if type(a) is not bool or type(b) is not bool:
                raise ValueError("calibration observations must be Boolean")
            disagreements += a != b
            n += 1
        # Sum_{look>=1} 1/(look*(look+1)) = 1.
        q_upper = disagreements / n + sqrt(log(look * (look + 1) / alpha) / (2 * n))
        if q_upper < 0.5:
            upper = (1 - sqrt(1 - 2 * q_upper)) / 2
            if upper <= max_noise:
                return Calibration(upper, n)
    return Calibration(None, n)


def decide(
    observations: Iterable[bool],
    calibration: Calibration,
    *,
    decisions: int = 1,
    alpha: float = 0.008,
    budget: int = 4096,
) -> Decision:
    """Stop at a symmetric random-walk boundary or abstain at the budget.

    Conditional on a valid calibration bound, independent flips give a
    wrong-boundary probability at most exp(-h * log((1-u)/u)).
    Allocate alpha across the declared number of decisions.
    """
    if decisions < 1 or budget < 1 or not 0 < alpha < 1:
        raise ValueError("invalid decision budget")
    u = calibration.upper_noise
    if u is None:
        return Decision(None, 0)
    if not 0 < u < 0.5:
        raise ValueError("invalid noise bound")
    h = ceil(log(decisions / alpha) / log((1 - u) / u))
    score = count = 0
    stream = iter(observations)
    while count < budget:
        try:
            bit = next(stream)
        except StopIteration:
            break
        if type(bit) is not bool:
            raise ValueError("observations must be Boolean")
        count += 1
        score += 1 if bit else -1
        if abs(score) >= h:
            return Decision(score > 0, count)
    return Decision(None, count)


def select_mapping_from_repeats(
    left: Mapping,
    right: Mapping,
    query: Query,
    observations: Iterable[Observation],
    calibration: Calibration,
    *,
    decisions: int = 1,
    alpha: float = 0.008,
    budget: int = 4096,
) -> tuple[Mapping | None, Decision]:
    """Opt-in two-candidate selection for repeated responses to one query.

    The caller must justify the symmetric binary flip model for candidate
    votes. Responses matching neither candidate cause abstention.
    """
    a, b = left.predict(query), right.predict(query)
    if a == b:
        return None, Decision(None, 0)

    def votes() -> Iterable[bool]:
        for obs in observations:
            if obs.query != query:
                raise ValueError("repeated responses must share the query")
            value = (obs.result, obs.carry)
            if value not in (a, b):
                raise ValueError("response matches neither candidate")
            yield value == a

    try:
        result = decide(votes(), calibration, decisions=decisions, alpha=alpha, budget=budget)
    except ValueError:
        return None, Decision(None, 0)
    chosen = None if result.bit is None else left if result.bit else right
    return chosen, result
