"""Independent per-task alignment, controlled probes versus matched controls."""
import json
from pathlib import Path

import numpy as np

from agi_ai.structural_transfer import adapt, learn_shared, ridge
from agi_ai.task_permutation import align_task, fit_task
from experiments.structural_transfer.run import data


def run():
    rows = []
    d, rank = 12, 4
    for seed in (131, 293, 479, 719, 1013):
        rng = np.random.default_rng(seed)
        shared = np.linalg.qr(rng.normal(size=(d*d, rank)))[0]
        other = np.linalg.qr(rng.normal(size=(d*d, rank)))[0]
        source_tasks = []
        for _ in range(24):
            x, y, _ = data(rng, 384, shared @ rng.normal(size=rank), d, .1)
            source_tasks.append((x, y))
        source, _ = learn_shared(source_tasks, rank)
        if seed == 131:
            np.savez_compressed(Path(__file__).with_name("weights_seed131.npz"), source=source)
        for regime in ("per_task", "both_operands", "unrelated"):
            for noise in (.05, .2):
                for trial in range(24):
                    perm = rng.permutation(d)
                    space = shared.reshape(d, d, rank)[perm]
                    if regime == "both_operands":
                        space = space[:, rng.permutation(d)]
                    elif regime == "unrelated":
                        space = other
                    space = space.reshape(shared.shape)
                    law = space @ rng.normal(size=rank)
                    xt, _, yt = data(rng, 256, law, d, 0)
                    xv, yv, _ = data(rng, 16, law, d, noise)
                    # Separate oracle streams with matched counts.
                    for rounds in (1, 3, 5):
                        for adaptive in (False, True):
                            def observe(a, b, rng=rng, law=law, noise=noise):
                                return np.outer(a, b).ravel() @ law + noise*rng.normal()
                            result = align_task(source, d, observe, rng, rounds=rounds,
                                                adaptive=adaptive)
                            xx = np.concatenate((result.features, xv))
                            yy = np.concatenate((result.responses, yv))
                            w, selected, _ = fit_task(result, source, xv, yv)
                            xr, yr, _ = data(rng, len(yy), law, d, noise)
                            arms = {"raw_same_probes": ridge(xx, yy, .1),
                                    "raw_random_probes": ridge(xr, yr, .1),
                                    "unaligned": adapt(xx, yy, source, .1),
                                    "aligned": adapt(xx, yy, result.basis, .1),
                                    "selected": w}
                            if regime == "per_task":
                                arms["oracle"] = adapt(xx, yy,
                                    source.reshape(d,d,rank)[perm].reshape(source.shape), .1)
                            row = {"seed": seed, "regime": regime, "noise": noise,
                                   "trial": trial, "rounds": rounds,
                                   "adaptive": adaptive, "labels": len(yy),
                                   "correct_coords": int((perm == result.permutation).sum())
                                   if regime == "per_task" else None,
                                   "selected": selected,
                                   "mse": {name: float(np.mean((xt @ coef - yt)**2))
                                           for name, coef in arms.items()}}
                            rows.append(row)
    out = Path(__file__).parent
    fields = {key: np.array([r[key] if r[key] is not None else -1 for r in rows])
              for key in rows[0] if key != "mse"}
    for key in rows[0]["mse"]:
        fields["mse_" + key] = np.array([r["mse"].get(key, np.nan) for r in rows])
    np.savez_compressed(out / "raw_results.npz", **fields)
    summary = []
    for regime in ("per_task", "both_operands", "unrelated"):
        for noise in (.05, .2):
            for rounds in (1, 3, 5):
                for adaptive in (False, True):
                    g = [r for r in rows if (r["regime"],r["noise"],r["rounds"],r["adaptive"])
                         == (regime,noise,rounds,adaptive)]
                    means = {k: float(np.mean([r["mse"][k] for r in g])) for k in g[0]["mse"]}
                    row = {"regime": regime, "noise": noise, "rounds": rounds,
                           "adaptive": adaptive, "labels": g[0]["labels"], **means,
                           "exact_permutation": sum(r["correct_coords"] == d for r in g)
                           if regime == "per_task" else None,
                           "raw_selected": sum(r["selected"] == "raw" for r in g)}
                    summary.append(row)
                    print(row, flush=True)
    (out / "results.json").write_text(json.dumps({
        "rows":len(rows), "source_labels_per_seed":24*384, "summary":summary},indent=2)+"\n")


if __name__ == "__main__":
    run()
