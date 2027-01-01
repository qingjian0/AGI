"""Compare static sparse pointer powers to exact scan, sparse and dense lookup."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from agi_ai.scaling_memory import JumpIndex, SparseLatest


def measured(fn, repeats=3):
    times = []
    for _ in range(repeats):
        start = perf_counter()
        out = fn()
        times.append(perf_counter()-start)
    return out, float(np.median(times))


def dense_latest(k, v, domain):
    last = np.full(domain+1, -1, dtype=np.int64)
    np.maximum.at(last, k, np.arange(len(k)))
    found = last >= 0
    last[found] = v[last[found]]
    last[~found] = domain
    return last


def dense_endpoint(table, q, hops):
    out = q.copy()
    for _ in range(hops):
        out = table[out]
    return np.where(out == len(table)-1, -1, out)


def sparse_endpoint(memory, q, hops):
    out = q.copy()
    for _ in range(hops):
        valid = out >= 0
        out = memory.read(np.maximum(out, 0))[0]
        out[~valid] = -1
    return out


def scan(k, v, q):
    # Exact vectorized baseline: scan retained writes in reverse, first match.
    return np.array([v[-(np.argmax(k[::-1] == x)+1)]
                     if np.any(k == x) else -1 for x in q], dtype=np.int64)


def run(seed, n, sparse):
    rng = np.random.default_rng(seed)
    domain = n*16
    keys = rng.choice(domain, n, replace=False)
    if sparse:
        keys = keys * (1 << 23) + 1
    order = rng.permutation(keys)
    # Prefix conflicting observations then final permutation cycle.
    k = np.r_[rng.choice(keys, size=3*n), order]
    v = np.r_[rng.choice(keys, size=3*n), np.roll(order, -1)]
    q = rng.choice(keys, size=1024)
    reference, build = measured(lambda: SparseLatest.build(k, v))
    jump, jump_build = measured(lambda: JumpIndex(reference, 4096))
    rows = {"seed": seed, "keys": n, "writes": len(k), "sparse_domain": sparse,
            "domain": int(keys.max())+1, "retained_pair_bytes": k.nbytes+v.nbytes,
            "sparse_bytes": reference.nbytes, "jump_bytes": jump.nbytes,
            "sparse_build_seconds": build, "jump_build_seconds": jump_build}
    one, scan_time = measured(lambda: scan(k, v, q[:256]), 2)
    assert np.array_equal(one, reference.read(q[:256])[0])
    _, sparse_time = measured(lambda: reference.read(q[:256]))
    rows["onehop"] = {"queries": 256, "exact_scan_seconds": scan_time,
                      "sparse_seconds": sparse_time}
    if not sparse:
        table, build_dense = measured(lambda: dense_latest(k, v, domain))
        assert np.array_equal(one, dense_endpoint(table, q[:256], 1))
        _, dt = measured(lambda: dense_endpoint(table, q[:256], 1))
        rows["onehop"]["dense_seconds"] = dt
        rows["dense_bytes"] = table.nbytes
        rows["dense_build_seconds"] = build_dense
    rows["long_hops"] = []
    # O(n) direct-table construction and O(log hops) jump construction are
    # accounted separately; sparse iterative reference on same keys.
    inverse = {int(x): i for i, x in enumerate(order)}
    for hops in (64, 1024, 4096):
        expected = order[(np.array([inverse[int(x)] for x in q])+hops) % n]
        a, slow = measured(lambda hops=hops: sparse_endpoint(reference, q, hops), 2)
        b, fast = measured(lambda hops=hops: jump.endpoint(q, hops)[0])
        assert np.array_equal(a, expected) and np.array_equal(b, expected)
        r = {"hops": hops, "queries": len(q), "exact_correct": len(q),
             "sparse_iteration_seconds": slow, "jump_query_seconds": fast}
        if not sparse:
            c, dense = measured(lambda hops=hops: dense_endpoint(table, q, hops))
            assert np.array_equal(c, expected)
            r["dense_iteration_seconds"] = dense
        rows["long_hops"].append(r)
    # Adversarial key distinction: an unseen key one ID away must not be
    # merged or accepted by a hash collision; coordinate renaming is not
    # learned/handled without a corresponding write.
    unused = int(keys[0])+1
    while unused in reference.keys:
        unused += 1
    assert reference.read([unused])[1].tolist() == [False]
    assert jump.endpoint([unused], 4096)[1].tolist() == [False]
    return rows


def main():
    results = [run(s, n, sparse) for s in (13, 29, 47)
               for n in (4096, 65536) for sparse in (False, True)]
    Path(__file__).with_name("results.json").write_text(json.dumps(results, indent=2)+"\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
