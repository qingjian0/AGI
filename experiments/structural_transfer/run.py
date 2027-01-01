"""Matched source/target label budgets, low-rank relation transfer and stress."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from agi_ai.structural_transfer import (
    adapt,
    learn_shared,
    relation_features,
    ridge,
    select_transfer,
)


def data(rng, n, law, dimension, noise):
    a = rng.choice((-1., 1.), size=(n, dimension))
    b = rng.choice((-1., 1.), size=(n, dimension))
    x = relation_features(a, b)
    y = x @ law
    return x, y + noise * rng.normal(size=n), y


def run():
    start = perf_counter()
    rows = []
    d, k = 12, 4
    supports = (4, 8, 16, 32, 64, 128)
    for seed in (13, 29, 47, 71, 101):
        rng = np.random.default_rng(seed)
        # Each independent source and target coefficient vector is random.
        shared = np.linalg.qr(rng.normal(size=(d*d, k)))[0]
        unrelated = np.linalg.qr(rng.normal(size=(d*d, k)))[0]
        learned = {}
        for tag, space in (("shared", shared), ("unrelated", unrelated)):
            tasks = []
            for _ in range(24):
                law = space @ rng.normal(size=k)
                x, y, _ = data(rng, 384, law, d, .1)
                tasks.append((x, y))
            learned[tag], _ = learn_shared(tasks, k)
        random = np.linalg.qr(rng.normal(size=(d*d, k)))[0]
        if seed == 13:
            np.savez_compressed(Path(__file__).with_name("weights_seed13.npz"),
                                shared=learned["shared"], unrelated=learned["unrelated"])
        # Target-law OOD: permute ONE operand's input symbols, relative to source.
        perm = rng.permutation(d)
        shifted = shared.reshape(d, d, k)[perm].reshape(d*d, k)
        for regime, space in (("related", shared), ("permuted", shifted),
                              ("unrelated_target", unrelated)):
            for trial in range(24):
                law = space @ rng.normal(size=k)
                x, y, _ = data(rng, max(supports), law, d, .1)
                xt, _, target = data(rng, 256, law, d, 0.)
                for n in supports:
                    # Same target labels and fixed regularization for all arms.
                    # Oracle is a diagnostic with true generating subspace.
                    arms = [("raw", ridge(x[:n], y[:n], 1.0))]
                    arms += [(name, adapt(x[:n], y[:n], basis, 1.0))
                             for name, basis in (
                        ("learned", learned["shared"]),
                        ("unrelated_source", learned["unrelated"]),
                        ("random", random),
                        ("oracle", space),
                    )]
                    gated, selected = select_transfer(x[:n], y[:n], learned["shared"])
                    arms.append(("support_loo", gated))
                    for name, w in arms:
                        error = float(np.mean((xt @ w-target)**2))
                        rows.append({"seed": seed, "regime": regime, "trial": trial,
                                     "support": n, "arm": name, "mse": error,
                                     "selected": selected if name == "support_loo" else None})
    raw = Path(__file__).with_name("raw_results.npz")
    np.savez_compressed(raw, **{key: np.array([r[key] if r[key] is not None else ""
                                              for r in rows]) for key in rows[0]})
    summary = []
    for seed in (13, 29, 47, 71, 101):
        for regime in ("related", "permuted", "unrelated_target"):
            for n in supports:
                group = [r for r in rows if r["seed"] == seed and r["regime"] == regime
                         and r["support"] == n]
                summary.append({"seed": seed, "regime": regime, "support": n,
                                "mean_mse": {arm: float(np.mean([r["mse"] for r in group
                                                               if r["arm"] == arm]))
                                             for arm in ("raw", "learned", "unrelated_source",
                                                         "random", "oracle", "support_loo")}})
    report = {"summary": summary, "raw_file": raw.name, "raw_rows": len(rows),
              "source_labels_per_learned_arm_per_seed": 24*384,
              "source_tasks": 24, "target_tasks_per_regime_per_seed": 24,
              "feature_dimension": d*d, "rank_supplied": k,
              "seconds": perf_counter()-start}
    Path(__file__).with_name("results.json").write_text(json.dumps(report, indent=2)+"\n")
    for regime in ("related", "permuted", "unrelated_target"):
        for n in supports:
            means = {arm: np.mean([r["mse"] for r in rows if r["regime"] == regime
                                   and r["support"] == n and r["arm"] == arm])
                     for arm in ("raw", "learned", "unrelated_source", "random", "oracle", "support_loo")}
            print(regime, n, means, flush=True)


if __name__ == "__main__":
    run()
