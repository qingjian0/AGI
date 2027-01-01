"""Deterministic free CPU benchmark for learned mappings and grouped evidence."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from random import Random
from time import perf_counter

from agi_ai.numeric_cognition import (
    Candidate,
    Evidence,
    Mapping,
    Observation,
    Query,
    disagreement_query,
    learn_candidates,
    select_mapping,
)


def observation(mapping: Mapping, query: Query) -> Observation:
    return Observation(query, *mapping.predict(query))


def raw_pair(model: Mapping | None, target: Mapping, rng: Random, length: int) -> int:
    """Evaluate counterfactual fixed-width arithmetic with independent Python integer oracle."""
    if model is None:
        return 0
    inverse = bytes(target.symbols[target.values.index(i)] for i in range(10))
    a = [rng.randrange(10) for _ in range(length)]
    b = [rng.randrange(10) for _ in range(length)]
    a2 = a.copy()
    i = rng.randrange(length)
    a2[i] = (a2[i] + 1) % 10
    op = rng.choice("+-")
    modulus = 10 ** length
    for v in (a, a2):
        left, right = bytes(inverse[i] for i in v), bytes(inverse[i] for i in b)
        aa, bb = int("".join(map(str, v))), int("".join(map(str, b)))
        truth = aa + bb if op == "+" else aa - bb
        expected = bytes(inverse[int(c)] for c in str(truth % modulus).zfill(length))
        flag = int(truth >= modulus) if op == "+" else int(truth < 0)
        if model.execute(op, left, right) != (expected, flag):
            return 0
    return 1


def run(worlds: int, output: Path, offset: int = 0) -> None:
    output.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, int | float | str]] = []
    fitted = []
    begin = perf_counter()
    for i in range(offset, offset + worlds):
        rng = Random(317000 + i)
        symbols = bytes(rng.sample(range(32, 127), 10))
        values = list(range(10))
        rng.shuffle(values)
        a = Mapping(symbols, tuple(values))
        j, k = rng.sample(range(10), 2)
        values[j], values[k] = values[k], values[j]
        b = Mapping(symbols, tuple(values))
        target, alternate = (a, b) if rng.randrange(2) else (b, a)
        queries = tuple(Query(op, x, y, c) for op in "+-" for x in symbols
                        for y in symbols for c in (0, 1))
        order = rng.sample(list(queries), 96)
        # Record source identities are not available during candidate generation.
        candidate_sets: list[tuple[str, tuple[Candidate, ...]]] = []
        for n, attempts in ((48, 48), (48, 192), (96, 192)):
            # use matched 60% mixture at both observation budgets
            r = Random(3171000 + i)
            idx = set(r.sample(range(n), round(.6 * n)))
            hist = tuple(observation(alternate if j in idx else target, q)
                         for j, q in enumerate(order[:n]))
            models = learn_candidates(symbols, hist, attempts=attempts, seed=3170+i)
            candidate_sets.append((f"learn{n}_{attempts}", models))
            if attempts == 192:
                residual = learn_candidates(symbols, hist, attempts=attempts,
                                            seed=3170+i, residual_search=True)
                candidate_sets.append((f"residual{n}_{attempts}", residual))
        candidate_sets.append(("oracle", (Candidate(target, 0, 0), Candidate(alternate, 0, 0))))
        query_pool = tuple(q for q in queries if q not in order)
        errors = [rng.random() < .2 for _ in range(5)]
        common_error = rng.random() < .2
        # Accuracy scored on all worlds, including no candidates or no query.
        for name, candidates in candidate_sets:
            mappings = {c.mapping for c in candidates}
            fitted.append({"world": i, "method": name, "alphabet": list(symbols),
                           "target_truth_for_eval": list(target.values),
                           "alternate_truth_for_eval": list(alternate.values),
                           "candidates": [{"values": list(c.mapping.values),
                                           "support": c.support,
                                           "observations": c.observations} for c in candidates]})
            qs = []
            available = query_pool
            for _ in range(5):
                q = disagreement_query(candidates, available)
                if q is None:
                    break
                qs.append(q)
                available = tuple(x for x in available if x != q)
            # Raw input does not contain correct values. Target channel is given.
            for scenario in ("independent", "shared_known", "shared_mislabeled"):
                ev = tuple(
                    Evidence(
                        "same" if scenario == "shared_known" else f"source{j}",
                        observation(
                            alternate if (errors[j] if scenario == "independent" else common_error)
                            else target,
                            q,
                        ),
                    )
                    for j, q in enumerate(qs)
                )
                selected = select_mapping(candidates, ev)
                strict = select_mapping(candidates, ev, min_margin=3)
                baseline = candidates[0].mapping if candidates and name != "oracle" else None
                for strategy, model in (("historical_top", baseline), ("grouped", selected.mapping),
                                        ("strict_margin", strict.mapping)):
                    rows.append({
                        "world": i, "candidate_method": name, "scenario": scenario,
                        "strategy": strategy, "candidates": len(candidates),
                        "target_present": int(target in mappings),
                        "alternate_present": int(alternate in mappings),
                        "both_present": int(target in mappings and alternate in mappings),
                        "query_count": len(qs),
                        "informative_groups": selected.independent_groups,
                        "correct": int(model == target),
                        "wrong": int(model is not None and model != target),
                        "reject": int(model is None),
                        "raw_pair8": raw_pair(model, target, Random(3172000+i), 8),
                        "raw_pair64": raw_pair(model, target, Random(3173000+i), 64),
                    })
        if (i+1-offset) % 25 == 0:
            print("worlds", i+1-offset, "elapsed", round(perf_counter()-begin, 2), flush=True)
    with (output/"numeric_cognition.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output/"numeric_cognition_models.jsonl").write_text(
        "".join(json.dumps(record, sort_keys=True)+"\n" for record in fitted)
    )
    summary = []
    for method in ("learn48_48", "learn48_192", "learn96_192",
                   "residual48_192", "residual96_192", "oracle"):
        for scenario in ("independent", "shared_known", "shared_mislabeled"):
            for strategy in ("historical_top", "grouped", "strict_margin"):
                sel = [r for r in rows if (r["candidate_method"],r["scenario"],r["strategy"])
                       == (method, scenario, strategy)]
                assert len(sel) == worlds
                sums = {k: sum(int(r[k]) for r in sel) for k in
                        ("target_present", "alternate_present", "both_present", "correct",
                         "wrong", "reject", "raw_pair8", "raw_pair64")}
                summary.append(dict(method=method, scenario=scenario, strategy=strategy,
                                    worlds=worlds, **sums))
    (output/"numeric_cognition.json").write_text(json.dumps(summary, indent=2)+"\n")
    print("worlds", worlds, "elapsed_seconds", perf_counter()-begin, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worlds", type=int, default=200)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("experiments/317/runs/main"))
    args = parser.parse_args()
    if args.worlds < 1:
        raise SystemExit("worlds must be positive")
    run(args.worlds, args.output, args.offset)
