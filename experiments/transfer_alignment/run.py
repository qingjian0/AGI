"""Separate target-environment calibration and independent target-law transfer."""
import json
from pathlib import Path

import numpy as np

from agi_ai.structural_transfer import adapt, learn_shared, ridge
from agi_ai.transfer_alignment import align_left, choose_basis
from experiments.structural_transfer.run import data


def run():
    rows = []
    diagnostics = []
    d, rank = 12, 4
    seeds = (13, 29, 47, 71, 101)
    for seed in seeds:
        rng = np.random.default_rng(seed)
        shared = np.linalg.qr(rng.normal(size=(d*d, rank)))[0]
        unrelated = np.linalg.qr(rng.normal(size=(d*d, rank)))[0]
        source_tasks = []
        for _ in range(24):
            x, y, _ = data(rng, 384, shared @ rng.normal(size=rank), d, .1)
            source_tasks.append((x, y))
        source, _ = learn_shared(source_tasks, rank)
        perm = rng.permutation(d)
        shifted = shared.reshape(d, d, rank)[perm].reshape(shared.shape)
        # A different permutation per task is a hard counterexample to the
        # shared-environment assumption, not just a new permutation.
        for regime, space in (("related", shared), ("permuted", shifted),
                              ("unrelated", unrelated), ("changing", shared)):
            def draw(space=space, regime=regime, rng=rng, d=d, rank=rank):
                if regime == "changing":
                    space = space.reshape(d, d, rank)[rng.permutation(d)].reshape(space.shape)
                return space @ rng.normal(size=rank)
            calibration = []
            for _ in range(16):
                x, y, _ = data(rng, 192, draw(), d, .1)
                calibration.append((x, y))
            target, _ = learn_shared(calibration, rank)
            aligned, guessed, discrepancy = align_left(source, target, d)
            # Fit basis on calibration tasks, gate on distinct calibration
            # validation tasks, and evaluate on entirely new target tasks.
            validation = []
            for _ in range(8):
                x, y, _ = data(rng, 64, draw(), d, .1)
                validation.append((x[:32], y[:32], x[32:], y[32:]))
            candidates = {"raw": None, "source": source, "target": target,
                          "aligned": aligned}
            chosen, _, scores = choose_basis(validation, candidates)
            expected = perm if regime == "permuted" else np.arange(d)
            diagnostics.append({"seed": seed, "regime": regime,
                                "perm_correct": int((guessed == expected).sum())
                                if regime in ("related", "permuted") else None,
                                "discrepancy": discrepancy, "chosen": chosen,
                                "validation_mse": scores})
            if seed == 13 and regime == "permuted":
                np.savez_compressed(Path(__file__).with_name("weights_seed13.npz"),
                                    source=source, target=target, aligned=aligned,
                                    inferred_permutation=guessed)
            for trial in range(24):
                law = draw()
                x, y, _ = data(rng, 128, law, d, .1)
                xt, _, ytrue = data(rng, 256, law, d, 0)
                for n in (8, 16, 32, 64, 128):
                    arms = {label: ridge(x[:n], y[:n]) if basis is None
                            else adapt(x[:n], y[:n], basis)
                            for label, basis in candidates.items()}
                    arms["selected"] = arms[chosen]
                    for name, w in arms.items():
                        rows.append({"seed": seed, "regime": regime, "trial": trial,
                                     "support": n, "arm": name,
                                     "mse": float(np.mean((xt @ w - ytrue)**2))})
    out = Path(__file__).parent
    np.savez_compressed(out / "raw_results.npz", **{
        key: np.array([r[key] for r in rows]) for key in rows[0]})
    summary = []
    for regime in ("related", "permuted", "unrelated", "changing"):
        for n in (8, 16, 32, 64, 128):
            scores = {arm: float(np.mean([r["mse"] for r in rows if r["regime"] == regime
                                         and r["support"] == n and r["arm"] == arm]))
                      for arm in ("raw", "source", "target", "aligned", "selected")}
            summary.append({"regime": regime, "support": n, **scores})
            print(regime, n, scores, flush=True)
    report = {"summary": summary, "diagnostics": diagnostics,
              "source_labels_per_seed": 24*384, "environment_fit_labels_per_regime": 16*192,
              "environment_validation_labels_per_regime": 8*64,
              "total_target_tasks": 5*4*24, "rows": len(rows)}
    (out / "results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    run()
