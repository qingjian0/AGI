"""Static dual-code directions for exact or ridge-regularized delta writes."""

import numpy as np


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def geometry_routes(e, banks):
    n = len(e)
    gram = (e @ e.T) ** 2
    counts = np.zeros(banks, dtype=int)
    total = np.zeros((n, banks), dtype=np.float64)
    route = np.empty(n, dtype=np.uint8)
    cap = (n + banks - 1) // banks
    for i in range(n):
        b = int(np.argmin(np.where(counts < cap, total[i], np.inf)))
        route[i] = b
        counts[b] += 1
        total[:, b] += gram[:, i]
    return route


def dual_directions(e, routes, ridge=0.0):
    """D rows satisfy K D^T=I per bank at full row rank, ridge=0."""
    out = np.empty_like(e)
    for b in np.unique(routes):
        ids = np.flatnonzero(routes == b)
        keys = e[ids].astype(np.float64)
        gram = keys @ keys.T
        if ridge == 0 and np.linalg.matrix_rank(gram) < len(ids):
            raise ValueError("rank-deficient bank")
        out[ids] = np.linalg.solve(gram + ridge * np.eye(len(ids)), keys)
    return out


def encode(e, routes, keys, values, rates, directions=None):
    """Use fixed codebook and routes across a contiguous stream, batch first."""
    n = len(keys)
    width = e.shape[1]
    state = np.zeros((n, int(routes.max()) + 1, width, width), dtype=e.dtype)
    directions = e if directions is None else directions
    batch = np.arange(n)
    for t in range(keys.shape[1]):
        kid = keys[:, t]
        b = routes[kid]
        current = state[batch, b]
        k = e[kid]
        residual = e[values[:, t]] - np.einsum("bi,bij->bj", k, current)
        state[batch, b] = (
            current
            + directions[kid, :, None] * residual[:, None, :] * rates[kid, None, None]
        )
    return state


def lookup(e, routes, state, q, depth):
    batch = np.arange(len(q))
    for _ in range(depth):
        s = state[batch, routes[q]]
        q = (np.einsum("bi,bij->bj", e[q], s) @ e.T).argmax(1)
    return q
