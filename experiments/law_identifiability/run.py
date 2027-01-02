"""Sparse high-order interaction induction: hash, peel, full pursuit.

All query policies use equal *distinct* discovery calls and fixed uniform audit.
The full-support OMP baseline evaluates every Walsh coordinate per iteration.
No neural updates. Ground truth generated only for offline evaluation.
"""
import json
import random
from pathlib import Path
from time import perf_counter

from agi_ai.sparse_walsh import SparseLaw, audit_frozen, discover

SEEDS = (1501, 1507, 1511, 1523, 1531)
MODES = ("clean", "outside_cap", "discovery_noise", "rare_patch", "late_change")
METHODS = ("hash", "hash_peel", "hash_exact_peel", "random_omp")
WORLDS = 8
AUDIT = 48
HOLD = 128
CAP = 4


def truth_world(seed, n, world, mode):
    rng = random.Random(seed*1000+n*100+world)
    supports = rng.sample(range(1 << n), 12 if mode == "outside_cap" else CAP)
    # Guarantee at least one high-degree interaction in every family.
    while max(k.bit_count() for k in supports) < n//2:
        supports = rng.sample(range(1 << n), len(supports))
    law = SparseLaw(n, tuple(sorted((k, float(rng.choice([-4, -3, -2, -1, 1, 2, 3, 4])))
                                    for k in supports)))
    patch = rng.randrange(1 << n)
    noise = (set(rng.sample(range(1 << n), (1 << n)//10))
             if mode == "discovery_noise" else set())

    def stationary(x):
        return law.predict(x) + (6 if mode == "rare_patch" and x == patch else 0)

    def observed(x):
        return stationary(x) + (4 if mode == "discovery_noise" and x in noise else 0)

    def final(x):
        return stationary(x) + (2 if mode == "late_change" else 0)

    return law, stationary, observed, final


def exact(law, candidate):
    a, b = dict(law.terms), dict(candidate.terms)
    return all(abs(a.get(k, 0)-b.get(k, 0)) < 1e-6 for k in a.keys() | b.keys())


def run():
    rows, times = [], []
    for n in (12, 16):
        for sketch_count in (1, 3):
            budget = (n+1)*8*sketch_count
            for mode in MODES:
                for seed in SEEDS:
                    for world in range(WORLDS):
                        truth, station, read, final = truth_world(seed, n, world, mode)
                        # Held distribution is matched across policies and generated
                        # independently; these samples are for offline scoring only.
                        hrng = random.Random(seed*10000+world+81)
                        held = hrng.sample(range(1 << n), HOLD)
                        dseed = seed*101+world
                        for method in METHODS:
                            start = perf_counter()
                            law, ledger, info = discover(
                                n, read, budget=budget, max_terms=CAP,
                                seed=dseed, method=method,
                            )
                            elapsed = perf_counter()-start
                            result = audit_frozen(law, ledger, station, samples=AUDIT,
                                                  seed=dseed+718)
                            exact_current = exact(truth, law) and mode != "rare_patch"
                            exact_final = exact_current and mode != "late_change"
                            # Only uniformly sampled held interventions not seen in
                            # discovery are used in per-arm point accuracy.
                            fresh = [x for x in held if x not in ledger]
                            hit = sum(abs(law.predict(x)-final(x)) < 1e-6 for x in fresh)
                            rows.append({
                                "n": n, "sketch_count": sketch_count, "mode": mode,
                                "seed": seed, "world": world, "method": method,
                                "discovery": len(ledger), "audit": result.samples,
                                "candidates": info["candidate_count"], "peel": info["peel_rounds"],
                                "exact_current": exact_current, "exact_final": exact_final,
                                "accepted": result.accepted,
                                "wrong_accept": result.accepted and not exact_final,
                                "held_n": len(fresh), "held_correct": hit,
                                "audit_mismatches": result.mismatches,
                                "high_degree": max(k.bit_count() for k, _ in truth.terms),
                            })
                            if mode == "clean":
                                times.append({"n": n, "sketch_count": sketch_count,
                                                  "world": world, "seed": seed, "method": method,
                                                  "discovery_seconds": elapsed})
                print(n, sketch_count, mode, flush=True)
    return rows, times


if __name__ == "__main__":
    rows, times = run()
    sums = {}
    for r in rows:
        key = f'{r["n"]}/{r["sketch_count"]}/{r["mode"]}/{r["method"]}'
        count = sums.setdefault(key, {"worlds": 0, "discovery": 0, "audit": 0,
                                          "exact_current": 0, "exact_final": 0, "accepted": 0,
                                          "wrong_accept": 0, "held_n": 0, "held_correct": 0,
                                          "candidates": 0, "peel": 0})
        count["worlds"] += 1
        for k in count.keys()-{"worlds"}:
            count[k] += r[k]
    payload = {"seeds": SEEDS, "audit": AUDIT, "hold": HOLD, "cap": CAP,
                   "worlds_per_seed": WORLDS, "totals": sums, "rows": rows}
    path = Path(__file__).parent
    (path/"results.json").write_text(json.dumps(payload, sort_keys=True, separators=(",", ":")))
    (path/"timing.json").write_text(json.dumps(times, sort_keys=True, separators=(",", ":")))
