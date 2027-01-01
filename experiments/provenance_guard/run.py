"""Finite-sample lineage guard, paired fixed budget and early stopping."""

import json
from collections import defaultdict
from pathlib import Path
from random import Random

from agi_ai.provenance_guard import certify

SEEDS = (13, 29, 47, 71, 101)
REGIMES = ("clean", "bounded_bad", "stale", "hidden_common")
BUDGET = 24


def evaluate(obs, *, k, diverse, sequential):
    # Counting aliases as independent is the naive comparison; group IDs are
    # retained in the alternative. Policy order is fixed before observing votes.
    if not diverse:
        obs = [(i, bit) for i, (_, bit) in enumerate(obs)]
    if sequential:
        for n in range(1, len(obs) + 1):
            verdict = certify(obs[:n], k=k, p=0.12, max_looks=len(obs))
            if verdict.answer is not None:
                return verdict, n
    return certify(obs, k=k, p=0.12, max_looks=len(obs) if sequential else 1), len(obs)


def main():
    rows = []
    for seed in SEEDS:
        rng = Random(seed)
        for regime in REGIMES:
            totals = defaultdict(lambda: defaultdict(int))
            for _ in range(1000):
                truth = rng.randrange(2)
                wrong = [rng.random() < 0.12 for _ in range(32)]
                if regime == "bounded_bad":
                    for k in rng.sample(range(32), 3):
                        wrong[k] = True
                elif regime == "stale":
                    # Three fixed stale lineages hold previous opposite truth.
                    wrong[:3] = [True] * 3
                elif regime == "hidden_common":
                    # Distinct declared groups silently copy the SAME source.
                    common = rng.random() < 0.12
                    wrong = [common] * 32
                votes = [truth ^ v for v in wrong]
                alias_ids = rng.sample(range(32 * 4), BUDGET)
                random_obs = [(a // 4, votes[a // 4]) for a in alias_ids]
                diverse_obs = [(g, votes[g]) for g in rng.sample(range(32), BUDGET)]
                for budget in (8, 24):
                    for label, obs, kwargs in (
                        (
                            "naive_alias_fixed",
                            random_obs,
                            {"k": 0, "diverse": False, "sequential": False},
                        ),
                        ("group_fixed", random_obs, {"k": 0, "diverse": True, "sequential": False}),
                        (
                            "robust_group_fixed",
                            random_obs,
                            {"k": 3, "diverse": True, "sequential": False},
                        ),
                        (
                            "robust_diverse_fixed",
                            diverse_obs,
                            {"k": 3, "diverse": True, "sequential": False},
                        ),
                        (
                            "robust_diverse_sequential",
                            diverse_obs,
                            {"k": 3, "diverse": True, "sequential": True},
                        ),
                        (
                            "sensitivity_k8",
                            diverse_obs,
                            {"k": 8, "diverse": True, "sequential": False},
                        ),
                        (
                            "coarse_all_may_share",
                            [(0, bit) for _, bit in diverse_obs],
                            {"k": 0, "diverse": True, "sequential": False},
                        ),
                    ):
                        verdict, calls = evaluate(obs[:budget], **kwargs)
                        t = totals[f"{label}_b{budget}"]
                        t[
                            "correct"
                            if verdict.answer == truth
                            else "abstain"
                            if verdict.answer is None
                            else "wrong"
                        ] += 1
                        t["calls"] += calls
                        t["groups"] += verdict.groups
            rows.append({"seed": seed, "regime": regime, "results": totals})
    Path(__file__).with_name("results.json").write_text(json.dumps(rows, indent=2) + "\n")
    for regime in REGIMES:
        print(regime)
        for label in rows[0]["results"]:
            total = defaultdict(int)
            for row in rows:
                if row["regime"] == regime:
                    for k, v in row["results"][label].items():
                        total[k] += v
            print(label, dict(total))


if __name__ == "__main__":
    main()
