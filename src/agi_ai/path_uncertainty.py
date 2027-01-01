"""Conditional path probability and fixed-budget Bayesian audit allocation.

Requires independent per-edge posteriors and independent symmetric audit errors.
Correlated or misspecified channels invalidate the path confidence.
"""
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class PathResult:
    answer: tuple[int, int] | None
    path: tuple[int, ...]
    confidence: float


def posterior(reports, last_probability, size):
    """Two-symbol report family; unseen alternatives share residual mass."""
    if not reports or not 0 <= last_probability <= 1 or size < 2:
        raise ValueError("invalid posterior")
    if any(not 0 <= r < size for r in reports):
        raise ValueError("invalid report")
    last = reports[-1]
    others = set(reports) - {last}
    if len(others) > 1:
        raise ValueError("outside binary report family")
    others = others or (set(range(size)) - {last})
    p = [0.] * size
    p[last] = last_probability
    for k in others:
        p[k] = (1-last_probability)/len(others)
    return p


def update(p, observed, noise):
    """Bayesian update for an independent symmetric categorical channel."""
    if not 0 < noise < .5 or not 0 <= observed < len(p):
        raise ValueError("invalid audit")
    base = noise/(len(p)-1)
    result = [x * (1-noise if i == observed else base) for i, x in enumerate(p)]
    norm = sum(result)
    if not norm:
        raise ValueError("impossible audit")
    return [x/norm for x in result]


def walk(values, confidence, start):
    """Probability all edges on a proposed terminating path are correct.

    This is a lower bound on correct answer (endpoint AND hops) under
    correctly specified independent posteriors, not a distribution-free bound.
    """
    path = []
    seen = set()
    logs = 0.
    node = start
    while 0 <= node < len(values) and node not in seen:
        seen.add(node)
        path.append(node)
        q = confidence[node]
        logs += math.log(q) if q > 0 else -math.inf
        nxt = values[node]
        if nxt == node:
            return PathResult((node, len(path)-1), tuple(path), math.exp(logs))
        node = nxt
    return PathResult(None, tuple(path), 0.)


def allocate(posteriors, start, audit, budget, noise, *, mode="path"):
    """Recompute candidate path after each noisy audit; allocate largest risk.

    Same number of audits as global greedy; repeats allowed, with genuinely
    independent evidence needed for their Bayesian interpretation.
    """
    if mode not in ("path", "global") or budget < 0:
        raise ValueError("invalid allocation")
    rows = [list(row) for row in posteriors]
    values = [max(range(len(p)), key=p.__getitem__) for p in rows]
    conf = [p[k] for p, k in zip(rows, values, strict=True)]
    calls = []
    for _ in range(budget):
        result = walk(values, conf, start)
        candidates = result.path if mode == "path" else range(len(rows))
        k = min(candidates, key=conf.__getitem__)
        rows[k] = update(rows[k], audit(k), noise)
        values[k] = max(range(len(rows[k])), key=rows[k].__getitem__)
        conf[k] = rows[k][values[k]]
        calls.append(k)
    return walk(values, conf, start), calls
