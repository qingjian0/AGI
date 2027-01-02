"""Paired zero-extra-query coefficient refit after matched OMP induction."""
import json
from pathlib import Path

from agi_ai.sparse_walsh import audit_frozen, discover, robust_refit
from experiments.law_identifiability.run import (
    AUDIT,
    CAP,
    SEEDS,
    WORLDS,
    exact,
    truth_world,
)


def run():
    rows = []
    for n in (12, 16):
        for count in (1, 3):
            budget = (n+1)*8*count
            for mode in ("clean", "discovery_noise", "rare_patch"):
                for seed in SEEDS:
                    for world in range(WORLDS):
                        truth, station, read, _ = truth_world(seed, n, world, mode)
                        dseed = seed*101+world
                        proposal, ledger, _ = discover(
                            n, read, budget=budget, max_terms=CAP, seed=dseed,
                            method="random_omp",
                        )
                        refit = robust_refit(proposal, ledger)
                        before = audit_frozen(
                            proposal, ledger, station, samples=AUDIT, seed=dseed+718
                        )
                        after = audit_frozen(
                            refit, ledger, station, samples=AUDIT, seed=dseed+718
                        )
                        rows.append({
                            "n": n, "count": count, "mode": mode, "seed": seed,
                            "world": world, "support_correct": {
                                k for k, _ in proposal.terms
                            } == {k for k, _ in truth.terms},
                            "before_exact": exact(truth, proposal) and mode != "rare_patch",
                            "after_exact": exact(truth, refit) and mode != "rare_patch",
                            "before_accept": before.accepted, "after_accept": after.accepted,
                            "discovery": budget, "audit_each": AUDIT,
                        })
    return rows


if __name__ == "__main__":
    rows = run()
    totals = {}
    for r in rows:
        key = f'{r["n"]}/{r["count"]}/{r["mode"]}'
        count = totals.setdefault(key, {"worlds": 0, "support_correct": 0,
                                        "before_exact": 0, "after_exact": 0,
                                        "before_accept": 0, "after_accept": 0})
        count["worlds"] += 1
        for k in count.keys()-{"worlds"}:
            count[k] += r[k]
    Path(__file__).with_suffix(".json").write_text(json.dumps(
        {"rows": rows, "totals": totals}, sort_keys=True, separators=(",", ":")
    ))
