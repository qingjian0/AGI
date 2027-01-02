"""Matched observation budgets for current partial-law certificates."""
import json
import random
from pathlib import Path

from agi_ai.dynamic_law_evidence import LawEvidence

N = 11
SEEDS = (1213, 1217, 1223, 1229, 1231)
BUDGETS = (2, 4, 6)
MODES = ("random_fresh", "active_fresh", "active_anchor", "affine")


def endpoint(law, start, depth):
    for _ in range(depth):
        start = law[start]
    return start


def sample_law(rng, kind):
    a, b = rng.randrange(N), rng.randrange(N)
    if kind == "affine":
        return [(a*x+b) % N for x in range(N)]
    if kind == "quadratic":
        c = rng.randrange(1, N)
        return [(c*x*x+a*x+b) % N for x in range(N)]
    return [rng.randrange(N) for _ in range(N)]


def evaluate(seed, condition, budget, mode):
    rng = random.Random(seed)
    out = {"worlds": 0, "queries": 0, "correct": 0, "wrong": 0, "rejected": 0,
               "paired": 0, "shift_witness": 0, "affine_empty": 0, "conflict": 0}
    for _ in range(256):
        old = sample_law(rng, "affine")
        if condition == "stable_affine":
            new = old[:]
        elif condition == "stable_quadratic":
            old = sample_law(rng, "quadratic")
            new = old[:]
        elif condition in ("silent_switch", "late_switch"):
            new = sample_law(rng, "random")
        else:
            # Adversarial held family matches two old anchor values exactly.
            new = sample_law(rng, "random")
        keys = rng.sample(range(N), 2)
        hist = {k: old[k] for k in keys}
        if condition == "adversarial":
            for k in hist:
                new[k] = old[k]
        starts = rng.sample(range(N), 2)
        targets = [(x, 16) for x in starts]
        order = rng.sample(range(N), N)
        e = LawEvidence(N, hist)
        for step in range(budget):
            available = [x for x in order if x not in e.current]
            if mode == "random_fresh":
                q = available[0]
            elif mode == "active_anchor" and step == 0:
                q = keys[0]
            elif mode == "affine":
                # Ask a maximally discriminative point in current affine family.
                cand = e.affine_candidates()
                q = max(available, key=lambda x: len({(a*x+b) % N for a,b in cand}))
            else:
                q = e.next_query(targets)
                if q is None:
                    q = available[0]
            law = old if condition == "late_switch" else new
            e.observe(q, law[q])
            out["queries"] += 1
        out["worlds"] += 1
        out["shift_witness"] += e.shift_witness
        out["affine_empty"] += not e.affine_candidates()
        out["conflict"] += e.conflict
        ok = []
        for start, depth in targets:
            if mode == "affine":
                # Established candidate-family comparator: fit historical plus
                # fresh data, prefer current on duplicate coordinates.
                cand = e.affine_candidates(historical=True)
                possible = {endpoint([(a*x+b) % N for x in range(N)], start, depth)
                            for a,b in cand}
                pred = next(iter(possible)) if len(possible) == 1 else None
            else:
                pred, _ = e.trace(start, depth)
            truth = endpoint(new, start, depth)
            out["rejected"] += pred is None
            out["correct"] += pred == truth
            out["wrong"] += pred is not None and pred != truth
            ok.append(pred == truth)
        out["paired"] += all(ok)
    return dict(seed=seed, condition=condition, budget=budget, mode=mode, **out)


def main():
    rows = [evaluate(s, c, b, m) for s in SEEDS
            for c in ("stable_affine", "stable_quadratic", "silent_switch",
                      "adversarial", "late_switch")
            for b in BUDGETS for m in MODES]
    Path(__file__).with_name("results.json").write_text(json.dumps(rows, indent=2)+"\n")
    for c in sorted({r["condition"] for r in rows}):
        for m in MODES:
            subset = [r for r in rows if r["condition"] == c and r["mode"] == m and r["budget"] == 4]
            print(c,m,{k:sum(r[k] for r in subset) for k in
                       ("correct","wrong","rejected","paired","shift_witness","affine_empty")})


if __name__ == "__main__":
    main()
