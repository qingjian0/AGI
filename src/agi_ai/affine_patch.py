"""Conditional discovery of a changed affine subspace from interventions.

Old law, binary intervention axes and a constant-amplitude affine-patch prior
are supplied. A discovered patch is a hypothesis, never an exact certificate
on unobserved points. Under noiseless membership, a positive anchor and rank
<= cap, syndrome elimination reconstructs the patch without enumerating it.
"""
import math
from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class AffinePatch:
    dimensions: int
    anchor: int
    labels: tuple[int, ...]
    rank: int
    amplitude: float

    def __post_init__(self):
        n, r = self.dimensions, self.rank
        if (type(n) is not int or not 1 <= n <= 24 or type(r) is not int
                or not 0 <= r <= n or type(self.anchor) is not int
                or not 0 <= self.anchor < 1 << n or type(self.labels) is not tuple
                or len(self.labels) != n or any(type(s) is not int or not 0 <= s < 1 << r
                                                for s in self.labels)
                or type(self.amplitude) not in (int, float) or not math.isfinite(self.amplitude)
                or self.amplitude == 0):
            raise ValueError("invalid patch")
        basis = {}
        for s in self.labels:
            while s and s.bit_length() in basis:
                s ^= basis[s.bit_length()]
            if s:
                basis[s.bit_length()] = s
        if len(basis) != r:
            raise ValueError("label rank mismatch")

    def predict(self, point):
        if type(point) is not int or not 0 <= point < 1 << self.dimensions:
            raise ValueError("invalid intervention")
        x = point ^ self.anchor
        syndrome = 0
        while x:
            bit = x & -x
            syndrome ^= self.labels[bit.bit_length()-1]
            x ^= bit
        return self.amplitude if syndrome == 0 else 0.


def induce_affine_patch(dimensions, anchor, amplitude, membership, *, rank_cap=4, check_all=True):
    """Recover GF(2) quotient labels from membership equivalence queries.

    For each coordinate e_i, compare its unknown syndrome to *all* existing
    representative syndromes by evaluating a xor e_i xor representative.
    The sole matching representative is its label. With check_all=False,
    stop at the first match (valid under the exact coset assumption only;
    conflicting labels can then go undetected). If none matches, e_i adds
    an independent quotient dimension. Multiple matches contradict a coset.

    At most n*2**rank_cap membership requests, possibly fewer distinct points.
    `membership` is a callable returning bool or None (insufficient evidence).
    Returns None on budget exhaustion, ambiguity, inconsistent observations or
    excess rank. It does not turn candidate extrapolations into measurements.
    """
    if (type(dimensions) is not int or not 1 <= dimensions <= 24
            or type(anchor) is not int or not 0 <= anchor < 1 << dimensions
            or type(rank_cap) is not int or not 0 <= rank_cap <= min(dimensions, 8) or type(check_all) is not bool
            or type(amplitude) not in (int, float) or not math.isfinite(amplitude)
            or amplitude == 0):
        raise ValueError("invalid discovery options")
    if membership(anchor) is not True:
        return None
    reps, labels = [0], []
    for i in range(dimensions):
        bit = 1 << i
        matched = []
        for syndrome, rep in enumerate(reps):
            positive = membership(anchor ^ bit ^ rep)
            if positive is None:
                return None
            if type(positive) is not bool:
                raise ValueError("membership must be bool or None")
            if positive:
                matched.append(syndrome)
                if not check_all:
                    break
        if len(matched) > 1:
            return None
        if matched:
            labels.append(matched[0])
        else:
            if len(reps) >= 1 << rank_cap:
                return None
            labels.append(len(reps))
            reps += [r ^ bit for r in reps]
    return AffinePatch(dimensions, anchor, tuple(labels), len(reps).bit_length()-1,
                       amplitude)


def majority(values):
    """Strict categorical majority, no confidence claim under correlated noise."""
    vals = list(values)
    if not vals or any(type(v) not in (int, float) or not math.isfinite(v) for v in vals):
        raise ValueError("invalid measurement")
    v, count = Counter(vals).most_common(1)[0]
    return float(v) if count*2 > len(vals) else None
