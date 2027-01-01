"""Exact mixed-workload comparison including index maintenance."""
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from agi_ai.dynamic_index import DynamicIndex


class Dense:
    def __init__(self, edge):
        self.edge = np.r_[np.where(edge < 0, len(edge), edge), len(edge)]

    def write(self, key, value):
        self.edge[key] = value if value >= 0 else len(self.edge) - 1

    def endpoint(self, queries, hops):
        pos = queries.copy()
        for _ in range(hops):
            pos = self.edge[pos]
        return np.where(pos == len(self.edge)-1, -1, pos)

    def nbytes(self):
        return self.edge.nbytes


class Static(Dense):
    """Strong dense power-table baseline, rebuild once after writes."""

    def write(self, key, value):
        super().write(key, value)
        self.jumps = None

    def __init__(self, edge):
        super().__init__(edge)
        self.jumps = None

    def endpoint(self, queries, hops):
        if self.jumps is None:
            self.jumps = [self.edge]
        while len(self.jumps) < hops.bit_length():
            self.jumps.append(self.jumps[-1][self.jumps[-1]])
        pos = queries.copy()
        for b in range(hops.bit_length()):
            if (hops >> b) & 1:
                pos = self.jumps[b][pos]
        return np.where(pos == len(self.edge)-1, -1, pos)

    def nbytes(self):
        return self.edge.nbytes + sum(j.nbytes for j in (self.jumps or [])[1:])


def deep_size(obj, seen):
    key = id(obj)
    if key in seen:
        return 0
    seen.add(key)
    size = sys.getsizeof(obj)
    if isinstance(obj, dict):
        size += sum(deep_size(k, seen) + deep_size(v, seen) for k, v in obj.items())
    elif isinstance(obj, (list, tuple, set)):
        size += sum(deep_size(v, seen) for v in obj)
    return size


def workload(seed, n, regime):
    rng = np.random.default_rng(seed)
    if regime == "local":
        order = rng.permutation(n).reshape(-1, 32)
        edge = np.empty(n, dtype=np.int64)
        edge[order] = np.roll(order, -1, axis=1)
        query_pool = order[0]
    else:
        order = rng.permutation(n)
        edge = np.empty(n, dtype=np.int64)
        edge[order] = np.roll(order, -1)
        query_pool = order[:32]
    rounds = []
    for i in range(16):
        if regime == "local":
            # Unrelated block churn; exact hot queries should reuse powers.
            keys = rng.choice(order[1:].ravel(), size=8, replace=False)
            vals = rng.choice(order[1:].ravel(), size=8)
        else:
            # Adversarial churn inside the queried path, with explicit missing.
            keys = np.array([order[8]])
            vals = np.array([-1 if i % 2 else order[9]])
        queries = rng.choice(query_pool, size=32)
        rounds.append((keys, vals, queries, 512 if i % 2 else 4096))
    return edge, rounds


def run(seed, n, regime):
    edge, rounds = workload(seed, n, regime)
    results = {}
    reference = None
    for name, cls in (("dense_direct", Dense), ("static_rebuild", Static),
                      ("dynamic", DynamicIndex),
                      ("capped_dynamic", lambda e: DynamicIndex(e, max_cached=512))):
        t = perf_counter()
        index = cls(edge)
        build = perf_counter()-t
        update = query = 0.
        answers = []
        for keys, vals, queries, hops in rounds:
            t = perf_counter()
            for k, v in zip(keys, vals, strict=True):
                index.write(k, v)
            update += perf_counter()-t
            t = perf_counter()
            if name in ("dynamic", "capped_dynamic"):
                answer = index.endpoint_batch(queries, hops)
            else:
                answer = index.endpoint(queries, hops)
            query += perf_counter()-t
            answers.append(answer)
        if reference is None:
            reference = answers
        else:
            assert all(np.array_equal(a, b) for a, b in zip(answers, reference, strict=True))
        if name in ("dynamic", "capped_dynamic"):
            bytes_ = deep_size(vars(index), set())
            extra = {"cache_entries": len(index.cache), "invalidated": index.invalidated,
                     "fallbacks": index.fallbacks}
        else:
            bytes_ = index.nbytes()
            extra = {}
        results[name] = {"build_seconds": build, "update_seconds": update,
                         "query_seconds": query, "total_seconds": build+update+query,
                         "estimated_retained_bytes": bytes_, **extra}
    return {"seed": seed, "n": n, "regime": regime, "queries": 512, "results": results}


def main():
    rows = [run(seed, n, regime) for seed in (13, 29, 47)
            for n in (4096, 65536) for regime in ("local", "churn")]
    Path(__file__).with_name("results.json").write_text(json.dumps(rows, indent=2)+"\n")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
