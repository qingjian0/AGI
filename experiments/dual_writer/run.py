"""Matched-memory comparison of static dual and delta associative writers."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from agi_ai.dual_writer import (
    dual_directions,
    encode,
    geometry_routes,
    lookup,
    normalize,
)


def episode(seed, n, active, delay):
    rng = np.random.default_rng(seed)
    ids = np.argsort(rng.random((n, 256)), axis=1)[:, :active]
    batch = np.arange(n)
    target = np.roll(ids, -1, axis=1)
    table = np.zeros((n, 256), dtype=np.uint8)
    table[batch[:, None], ids] = target
    # One contradictory old prefix per key, then cyclic mapping.
    old = np.roll(ids, 1, axis=1)
    keys = np.concatenate([ids, ids], axis=1)
    values = np.concatenate([old, target], axis=1)
    q = ids[:, 0]
    # Repeated random overwrites exclude q but alter other links.
    if delay:
        k = ids[batch[:, None], rng.integers(1, active, (n, delay))]
        v = ids[batch[:, None], rng.integers(0, active, (n, delay))]
        for t in range(delay):
            table[batch, k[:, t]] = v[:, t]
        keys = np.concatenate([keys, k], axis=1)
        values = np.concatenate([values, v], axis=1)
    return keys, values, q, table


def learned_rates(w, e):
    def linear(x, name):
        return x @ np.asarray(w[name + ".weight"], dtype=np.float32).T + np.asarray(
            w[name + ".bias"], dtype=np.float32
        )

    logit = linear(np.tanh(linear(linear(e, "write"), "score.0")), "score.2")[:, 0]
    return 1 / (1 + np.exp(-logit))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--output", type=Path, default=Path("results.json"))
    args = p.parse_args()
    raw = args.weights.read_bytes()
    w = json.loads(raw)
    e0 = normalize(np.asarray(w["embedding.weight"], dtype=np.float32))
    rows = []
    for seed in range(args.seeds):
        rng = np.random.default_rng(77201 + seed)
        for kind, e in [
            ("trained", e0),
            ("random", normalize(rng.normal(size=e0.shape).astype(np.float32))),
        ]:
            r16 = geometry_routes(e, 16)
            r24 = geometry_routes(e, 24)
            d0 = dual_directions(e, r16)
            d1 = dual_directions(e, r16, 0.1)
            arms = [
                ("delta16_learned", r16, None, learned_rates(w, e)),
                ("delta16_half", r16, None, np.full(256, 0.5, np.float32)),
                ("delta24_learned", r24, None, learned_rates(w, e)),
                ("delta24_unit", r24, None, np.ones(256, np.float32)),
                ("dual16_exact", r16, d0, np.ones(256, np.float32)),
                ("dual16_ridge", r16, d1, np.ones(256, np.float32)),
            ]
            for active, delay in [(64, 0), (256, 0), (256, 512)]:
                keys, values, q, truth = episode(56200 + seed, args.n, active, delay)
                exact = q
                gold = {}
                for j in range(1, 33):
                    exact = truth[np.arange(args.n), exact]
                    if j in [1, 8, 32]:
                        gold[j] = exact.copy()
                assert np.array_equal(gold[32], exact)
                direct = np.zeros_like(truth)
                for t in range(keys.shape[1]):
                    direct[np.arange(args.n), keys[:, t]] = values[:, t]
                q_direct = q.copy()
                direct_hits = {}
                for j in range(1, 33):
                    q_direct = direct[np.arange(args.n), q_direct]
                    if j in gold:
                        direct_hits[str(j)] = int((q_direct == gold[j]).sum())
                assert np.array_equal(direct, truth)
                for name, r, d, rate in arms:
                    start = perf_counter()
                    state = encode(e, r, keys, values, rate, d)
                    hits = {
                        str(dep): int((lookup(e, r, state, q, dep) == y).sum())
                        for dep, y in gold.items()
                    }
                    size = (
                        state[0].nbytes
                        + r.nbytes
                        + (0 if d is None else d.nbytes)
                        + e.nbytes
                        + rate.nbytes
                    )
                    rows.append(
                        {
                            "seed": seed,
                            "kind": kind,
                            "active": active,
                            "delay": delay,
                            "name": name,
                            "n": args.n,
                            "hits": hits,
                            "bytes": size,
                            "matrix_bytes": state[0].nbytes,
                            "route_bytes": r.nbytes,
                            "dual_bytes": 0 if d is None else d.nbytes,
                            "codebook_bytes": e.nbytes,
                            "rate_bytes": rate.nbytes,
                            "seconds": perf_counter() - start,
                        }
                    )
                rows.append(
                    {
                        "seed": seed,
                        "kind": kind,
                        "active": active,
                        "delay": delay,
                        "name": "latest_table",
                        "n": args.n,
                        "hits": direct_hits,
                        "bytes": 256,
                        "matrix_bytes": 0,
                        "route_bytes": 0,
                        "dual_bytes": 0,
                        "codebook_bytes": 0,
                        "rate_bytes": 0,
                    }
                )
            print(seed, kind, flush=True)
    args.output.write_text(
        json.dumps(
            {"source_sha256": hashlib.sha256(raw).hexdigest(), "rows": rows}, indent=2
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
