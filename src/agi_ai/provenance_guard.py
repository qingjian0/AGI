"""Finite-sample guard for binary conclusions from declared evidence lineages.

At most k groups can be arbitrary; honest groups have conditionally independent
error probability <= p. These assumptions must be externally justified.
Repeated observations from the same group do not add independent votes.
"""
import math
from dataclasses import dataclass
from functools import lru_cache


@lru_cache(maxsize=4096)
def false_tail(n: int, wrong_votes: int, k: int, p: float) -> float:
    """Upper bound on Pr(wrong votes >= observed count) under truth opposite."""
    if n < 0 or not 0 <= wrong_votes <= n or k < 0 or not 0 <= p < .5:
        raise ValueError('invalid evidence parameters')
    bad = min(n, k)
    threshold = wrong_votes - bad
    if threshold <= 0:
        return 1.
    honest = n - bad
    return min(1., sum(math.comb(honest, i)*p**i*(1-p)**(honest-i)
                       for i in range(threshold, honest+1)))


@dataclass(frozen=True)
class Verdict:
    answer: int | None
    groups: int
    bound: float


def certify(observations, *, k=0, p=.12, alpha=.05, max_looks=1):
    """Use first observation per declared group; duplicates add zero evidence.

    Union-bound alpha/max_looks supports checking up to max_looks prefixes
    under the declared conditional honest-group error model. This is a
    per-episode false-acceptance bound, not posterior confidence or a
    conditional error bound among accepted answers. Group assignments, budget
    k and honest error model are supplied—not self-certified.
    """
    if max_looks < 1 or not 0 < alpha < 1:
        raise ValueError('invalid testing budget')
    groups = {}
    for group, bit in observations:
        if bit not in (0, 1):
            raise ValueError('non-binary vote')
        groups.setdefault(group, bit)
    n = len(groups)
    ones = sum(groups.values())
    support = max(ones, n-ones)
    bound = false_tail(n, support, k, p)
    answer = int(ones > n-ones) if ones != n-ones and bound <= alpha/max_looks else None
    return Verdict(answer, n, bound)
