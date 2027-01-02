"""Matched three-sketch clean scaling beyond the initial finite grid."""
import json
from pathlib import Path
from time import perf_counter

from agi_ai.sparse_walsh import audit_frozen, discover
from experiments.law_identifiability.run import AUDIT, CAP, SEEDS, exact, truth_world


def run():
    rows = []
    for n in (20, 22):
        budget = (n+1)*8*3
        for seed in SEEDS:
            # Two deterministic worlds per seed, paired across arms.
            for world in (8, 9):
                truth, station, read, _ = truth_world(seed, n, world, "clean")
                dseed = seed*101+world
                # Rotate timing order across worlds and seeds.
                methods = ("hash_exact_peel", "random_omp")
                if (seed+world) % 2:
                    methods = methods[::-1]
                for method in methods:
                    t = perf_counter()
                    law, ledger, info = discover(
                        n, read, budget=budget, max_terms=CAP, seed=dseed, method=method
                    )
                    elapsed = perf_counter()-t
                    result = audit_frozen(law, ledger, station, samples=AUDIT, seed=dseed+718)
                    print(n, seed, world, method, exact(truth, law), elapsed, flush=True)
                    rows.append({
                        "n": n, "seed": seed, "world": world, "method": method,
                        "exact": exact(truth, law), "accepted": result.accepted,
                        "discovery": len(ledger), "audit": result.samples,
                        "candidates": info["candidate_count"], "seconds": elapsed,
                    })
    return rows


if __name__ == "__main__":
    rows = run()
    Path(__file__).with_suffix(".json").write_text(json.dumps(
        rows, sort_keys=True, separators=(",", ":")
    ))
