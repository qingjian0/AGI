"""Opt-in sparse interaction induction over binary interventions.

The candidate representation is the Walsh basis: no degree cutoff, explicit
list of candidate supports, or labels for interactions. Singleton hash bins
propose a support from its signs under coordinate shifts. Collisions can fool
this test, so discovered supports are only hypotheses, never certificates.
"""
import math
import random
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


def walsh_transform(values):
    """Unnormalized Walsh-Hadamard transform, order indexed by bit masks."""
    a = np.asarray(values, dtype=np.float64).copy()
    if a.ndim != 1 or len(a) == 0 or len(a) & (len(a) - 1):
        raise ValueError("expected a nonempty power-of-two vector")
    h = 1
    while h < len(a):
        pairs = a.reshape(-1, 2*h)
        x, y = pairs[:, :h].copy(), pairs[:, h:].copy()
        pairs[:, :h], pairs[:, h:] = x+y, x-y
        h *= 2
    return a


def signs(points, supports):
    return np.array([[1 - 2*((int(x) & int(k)).bit_count() % 2)
                      for k in supports] for x in points], dtype=np.float64)


def _validate(n, budget, max_terms):
    if type(n) is not int or not 1 <= n <= 24:
        raise ValueError("dimensions must be 1..24")
    if type(budget) is not int or not 1 <= budget <= 1 << n:
        raise ValueError("discovery budget must fit the intervention domain")
    if type(max_terms) is not int or not 1 <= max_terms <= budget:
        raise ValueError("invalid term cap")


def _read(observe, x, ledger):
    if x not in ledger:
        y = float(observe(x))
        if not math.isfinite(y):
            raise ValueError("nonfinite evidence")
        ledger[x] = y


def _independent_columns(n, b, rng):
    columns, span = [], {0}
    while len(columns) < b:
        v = rng.randrange(1, 1 << n)
        if v not in span:
            columns.append(v)
            span |= {v ^ s for s in span}
    return columns


def _subspace(columns):
    points = [0]
    for v in columns:
        points += [p ^ v for p in points]
    return points


def _bucket(k, columns):
    return sum(((k & v).bit_count() % 2) << j for j, v in enumerate(columns))


@dataclass(frozen=True, slots=True)
class SparseLaw:
    dimensions: int
    terms: tuple[tuple[int, float], ...]

    def __post_init__(self):
        if type(self.dimensions) is not int or not 1 <= self.dimensions <= 24:
            raise ValueError("invalid dimensions")
        if type(self.terms) is not tuple or any(type(t) is not tuple or len(t) != 2
                                                for t in self.terms):
            raise ValueError("terms must be immutable pairs")
        supports = set()
        for k, c in self.terms:
            if (type(k) is not int or not 0 <= k < 1 << self.dimensions
                    or k in supports or type(c) not in (int, float) or not math.isfinite(c)):
                raise ValueError("invalid interaction")
            supports.add(k)

    def predict(self, x):
        if type(x) is not int or not 0 <= x < 1 << self.dimensions:
            raise ValueError("invalid intervention")
        return math.fsum(c*(1-2*((x & k).bit_count() % 2)) for k, c in self.terms)


def _fit(points, values, supports):
    if not supports:
        return np.empty(0), values.copy()
    mat = signs(points, supports)
    coef = np.linalg.lstsq(mat, values, rcond=None)[0]
    return coef, values - mat @ coef


def _pursuit(n, ledger, cap, candidates=None):
    """Orthogonal matching pursuit using exact observed correlations.

    With candidates=None the strong baseline evaluates *all* Walsh supports
    using a dense transform, which costs O(n 2**n) per selected term.
    """
    points = list(ledger)
    values = np.array(list(ledger.values()))
    selected = []
    residual = values.copy()
    coef = np.empty(0)
    for _ in range(cap):
        if np.max(np.abs(residual)) < 1e-8:
            break
        if candidates is None:
            full = np.zeros(1 << n)
            full[points] = residual
            score = np.abs(walsh_transform(full))
            score[selected] = -1
            k = int(score.argmax())
            if score[k] < 1e-8:
                break
        else:
            remaining = sorted(candidates - set(selected))
            if not remaining:
                break
            score = np.abs(signs(points, remaining).T @ residual)
            j = int(score.argmax())
            if score[j] < 1e-8:
                break
            k = remaining[j]
        selected.append(k)
        coef, residual = _fit(points, values, selected)
    terms = tuple(sorted((k, float(c)) for k, c in zip(selected, coef, strict=True)
                         if abs(c) > 1e-8))
    return SparseLaw(n, terms)


def _propose(columns, spec, anchor=0):
    proposed = {}
    for u, c in enumerate(spec[0]):
        if abs(c) < 1e-8 or not np.allclose(np.abs(spec[1:, u]), abs(c),
                                           rtol=0., atol=1e-8):
            continue
        k = sum(int(v*c < 0) << i for i, v in enumerate(spec[1:, u]))
        if _bucket(k, columns) == u:
            proposed[k] = float(c*(1-2*((k & anchor).bit_count() % 2)))
    return proposed


def discover(n, observe, *, budget, max_terms, seed, method="hash", bucket_bits=3):
    """Discover without querying a full table; return hypothesis + exact ledger.

    A hash sketch queries a random b-dimensional subspace and n shifted copies.
    If exactly one support aliases into bucket u, transform magnitudes coincide
    and the signs reveal all n bits. No claim of robustness to noisy oracle.
    The comparator samples uniformly then performs exhaustive-correlation OMP.
    Both use exactly budget distinct observations; cache duplicates.
    """
    _validate(n, budget, max_terms)
    if method not in ("hash", "hash_peel", "hash_exact_peel", "random_omp"):
        raise ValueError("unknown method")
    if type(bucket_bits) is not int or not 1 <= bucket_bits <= n:
        raise ValueError("invalid bucket width")
    rng = random.Random(seed)
    ledger, candidates = {}, set()
    shifts = [0] + [1 << i for i in range(n)]
    sketches = 0
    sketch_data = []
    if method in ("hash", "hash_peel", "hash_exact_peel"):
        # Fixed maximum sketch query allocation, followed by uniform fill.
        nominal = len(shifts) * (1 << bucket_bits)
        for _ in range(budget // nominal):
            columns = _independent_columns(n, bucket_bits, rng)
            points = _subspace(columns)
            anchor = rng.randrange(1 << n)
            panels = [[anchor ^ x ^ s for x in points] for s in shifts]
            for panel in panels:
                for x in panel:
                    _read(observe, x, ledger)
            spec = np.array([walsh_transform([ledger[x] for x in panel])/len(panel)
                             for panel in panels])
            sketch_data.append((columns, panels, spec))
            candidates.update(_propose(columns, spec))
            sketches += 1
    # Draw from unobserved points without enumerating entire domain.
    while len(ledger) < budget:
        _read(observe, rng.randrange(1 << n), ledger)
    law = _pursuit(n, ledger, max_terms, candidates if method != "random_omp" else None)
    rounds = 0
    if method == "hash_exact_peel":
        # Estimate a provably exact coefficient conditional on a singleton
        # assumption, instead of regressing it against unmodeled interactions.
        # Multiple aliases can impersonate singleton signs; contradictory
        # coefficients are discarded. Final pursuit refits every proposal.
        guessed = {}
        for _ in range(max_terms):
            conflict = set()
            new = {}
            approx = SparseLaw(n, tuple(sorted(guessed.items())))
            for columns, panels, spec in sketch_data:
                fit_spec = np.array([
                    walsh_transform([approx.predict(x) for x in panel])/len(panel)
                    for panel in panels
                ])
                for k, c in _propose(columns, spec-fit_spec, panels[0][0]).items():
                    if k in guessed and abs(c) > 1e-8:
                        conflict.add(k)
                    if k in new and abs(new[k]-c) > 1e-8:
                        conflict.add(k)
                    new[k] = c
            new = {k: c for k, c in new.items() if k not in conflict and k not in guessed}
            if not new:
                break
            guessed.update(new)
            candidates.update(new)
            rounds += 1
        law = _pursuit(n, ledger, max_terms, candidates)
    elif method == "hash_peel":
        # Reuse exactly the same observed sketch panels. Subtract the fitted
        # interactions, then expose singleton bins previously masked by collisions.
        for _ in range(max_terms):
            before = len(candidates)
            for columns, panels, spec in sketch_data:
                fit_spec = np.array([
                    walsh_transform([law.predict(x) for x in panel])/len(panel)
                    for panel in panels
                ])
                candidates.update(_propose(columns, spec-fit_spec))
            if len(candidates) == before:
                break
            rounds += 1
            law = _pursuit(n, ledger, max_terms, candidates)
    return law, ledger, {"sketches": sketches, "peel_rounds": rounds,
                         "candidate_count": len(candidates)
                         if method != "random_omp" else 1 << n}


@dataclass(frozen=True, slots=True)
class Audit:
    accepted: bool
    samples: int
    mismatches: int
    error_fraction_upper: float


def audit_frozen(law, ledger, observe: Callable[[int], float], *, samples, seed,
                 alpha=.05, atol=1e-6):
    """Uniform fresh audit of a frozen proposal, under stationary clean responses.

    Acceptance is *not* full-function identification. Conditional on discovery
    evidence and a fixed proposal, if the remaining-domain error fraction is e,
    sampling without replacement gives P(no mismatch) <= (1-e)**samples.
    Hence a zero-error audit rejects e > 1-alpha**(1/samples) at level alpha.
    No guarantee for future change, nonuniform audit, or adaptive proposal edits.
    """
    if (type(samples) is not int or not 1 <= samples <= (1 << law.dimensions)-len(ledger)
            or not math.isfinite(alpha) or not 0 < alpha < 1 or not math.isfinite(atol)
            or atol < 0):
        raise ValueError("invalid audit")
    if any(type(x) is not int or not 0 <= x < 1 << law.dimensions for x in ledger):
        raise ValueError("invalid discovery ledger")
    rng = random.Random(seed)
    seen = set(ledger)
    mismatches = 0
    for _ in range(samples):
        while (x := rng.randrange(1 << law.dimensions)) in seen:
            pass
        seen.add(x)
        y = float(observe(x))
        if not math.isfinite(y):
            raise ValueError("nonfinite evidence")
        mismatches += abs(law.predict(x)-y) > atol
    return Audit(mismatches == 0, samples, mismatches,
                 1-alpha**(1/samples) if mismatches == 0 else 1.)


def robust_refit(law, ledger, *, retained_fraction=.8, iterations=8):
    """Refit a fixed support on the same evidence by least-trimmed squares.

    This is a deterministic local robust regression heuristic; no additional
    observations and no assumption that the support is correct. It can settle
    at a biased local solution, so independent validation is still mandatory.
    The original proposal is unchanged.
    """
    if (not math.isfinite(retained_fraction) or not 0 < retained_fraction <= 1
            or type(iterations) is not int or iterations < 1):
        raise ValueError("invalid robust fitting configuration")
    supports = [k for k, _ in law.terms]
    if not supports:
        return law
    if any(type(x) is not int or not 0 <= x < 1 << law.dimensions for x in ledger):
        raise ValueError("invalid discovery ledger")
    points, values = list(ledger), np.array(list(ledger.values()), dtype=np.float64)
    keep_count = math.floor(len(points)*retained_fraction)
    if keep_count < len(supports) or not np.isfinite(values).all():
        raise ValueError("insufficient or invalid evidence for robust refit")
    mat = signs(points, supports)
    coef = np.array([c for _, c in law.terms])
    for _ in range(iterations):
        idx = np.argsort(np.abs(values-mat@coef), kind="stable")[:keep_count]
        if np.linalg.matrix_rank(mat[idx]) != len(supports):
            break
        new = np.linalg.lstsq(mat[idx], values[idx], rcond=None)[0]
        if np.max(np.abs(new-coef)) < 1e-10:
            coef = new
            break
        coef = new
    return SparseLaw(law.dimensions, tuple(
        (k, float(c)) for k, c in zip(supports, coef, strict=True) if abs(c) > 1e-8
    ))
