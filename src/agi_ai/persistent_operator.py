"""Propagate finite episode hypotheses without silently resampling a law.

Each candidate supplies a deterministic map for every operation. A prior
posterior is shared over the entire episode, not independently per step.
This is exact *conditional on supplied hypotheses*, not law discovery.
"""
from collections import Counter
from math import fsum, isfinite


def endpoint_distribution(maps, weights, start, chain):
    """Exact terminal distribution for a fixed unknown episode law."""
    maps = tuple(tuple(tuple(row) for row in law) for law in maps)
    weights = tuple(weights)
    chain = tuple(chain)
    if not maps or len(maps) != len(weights) or not maps[0] or not maps[0][0]:
        raise ValueError("empty or mismatched hypothesis space")
    n, ops = len(maps[0][0]), len(maps[0])
    if any(len(law) != ops or any(len(row) != n or any(
            type(v) is not int or not 0 <= v < n for v in row) for row in law)
           for law in maps):
        raise ValueError("invalid transition map")
    if type(start) is not int or not 0 <= start < n or any(
            type(op) is not int or not 0 <= op < ops for op in chain):
        raise ValueError("invalid state or operation")
    if any(not isfinite(w) or w < 0 for w in weights) or not max(weights):
        raise ValueError("invalid weights")
    scale = max(weights)
    weights = tuple(w / scale for w in weights)
    total = fsum(weights)
    result = [0.] * n
    for law, w in zip(maps, weights, strict=True):
        state = start
        for op in chain:
            state = law[op][state]
        result[state] += w / total
    return tuple(result)


def resampled_distribution(maps, weights, start, chain):
    """Comparator: marginalize each step, incorrectly forgetting law identity."""
    # Validate input through the exact implementation.
    maps = tuple(tuple(tuple(row) for row in law) for law in maps)
    weights, chain = tuple(weights), tuple(chain)
    p = endpoint_distribution(maps, weights, start, ())
    endpoint_distribution(maps, weights, start, chain)
    scale = max(weights)
    weights = tuple(w / scale for w in weights)
    total = fsum(weights)
    n = len(p)
    matrices = []
    for op in range(len(maps[0])):
        rows = []
        for state in range(n):
            row = Counter()
            for law, w in zip(maps, weights, strict=True):
                row[law[op][state]] += w / total
            rows.append(row)
        matrices.append(rows)
    for op in chain:
        next_p = [0.] * n
        for state, mass in enumerate(p):
            for dest, prob in matrices[op][state].items():
                next_p[dest] += mass * prob
        p = next_p
    return tuple(p)
