"""Strong compressed direct-table reference avoiding per-hop binary search."""
import json
from pathlib import Path

import numpy as np

from agi_ai.scaling_memory import JumpIndex, SparseLatest
from experiments.scaling_memory.run import measured


def endpoint(ids, edge, q, hops):
    pos = np.searchsorted(ids, q)
    for _ in range(hops):
        pos = edge[pos]
    return ids[pos]


def row(seed, n):
    rng = np.random.default_rng(seed)
    keys = rng.choice(n*16, n, replace=False) * (1 << 23) + 1
    order = rng.permutation(keys)
    k = np.r_[rng.choice(keys, size=3*n), order]
    v = np.r_[rng.choice(keys, size=3*n), np.roll(order, -1)]
    q = rng.choice(keys, size=1024)
    memory, base = measured(lambda: SparseLatest.build(k, v))
    edge, edge_build = measured(lambda: np.searchsorted(memory.keys, memory.values))
    jump, jump_build = measured(lambda: JumpIndex(memory, 4096))
    results = []
    for hops in (64, 1024, 4096):
        a, slow = measured(lambda hops=hops: endpoint(memory.keys, edge, q, hops))
        b, fast = measured(lambda hops=hops: jump.endpoint(q, hops)[0])
        assert np.array_equal(a, b)
        results.append({"hops": hops, "compressed_direct_time": slow,
                        "jump_query_time": fast, "correct": len(q)})
    return {"seed": seed, "n": n, "compressed_direct_bytes": memory.keys.nbytes+edge.nbytes,
            "jump_bytes": jump.nbytes, "base_build": base, "edge_build": edge_build,
            "jump_build": jump_build, "results": results}


def main():
    rows = [row(s, n) for s in (13, 29, 47) for n in (4096, 65536)]
    Path(__file__).with_name("strong_reference.json").write_text(json.dumps(rows, indent=2)+"\n")


if __name__ == "__main__":
    main()
