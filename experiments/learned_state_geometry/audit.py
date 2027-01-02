"""Verify saved weights and inspect uncertainty collapse on the frozen paired panels."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments.learned_state_geometry.run import GeometryOperator, generate, tensors

OUT = Path(__file__).parent


def audit(row):
    seed, mode = row["seed"], row["mode"]
    model = GeometryOperator()
    with np.load(OUT / f"{seed}_{mode}.npz") as w:
        model.load_state_dict({k: torch.from_numpy(w[k]) for k in w.files})
    rng = np.random.default_rng(seed + 2000)
    digest = hashlib.sha256()
    results = []
    with torch.no_grad():
        for panel in row["panels"]:
            support, start, chain, out, novel = generate(rng, 256, panel["depth"], panel["family"])
            for a in (support, start, chain, out, novel):
                digest.update(a.tobytes())
            distinct = out[:, 0] != out[:, 1]
            s, x, c = tensors(np.repeat(support, 2, 0), start.reshape(-1), np.repeat(chain, 2, 0))
            arms = {}
            for arm in ("joint", "factorized", "path"):
                p = model(s, x, c, arm)
                target = p[torch.arange(len(p)), torch.from_numpy(out.reshape(-1))]
                pred = p.argmax(-1).reshape(-1, 2).numpy()
                good = pred == out
                assert int(good.sum()) == panel["metrics"][arm]["correct"]
                assert (
                    int((good.all(-1) & distinct).sum()) == panel["metrics"][arm]["distinct_pairs"]
                )
                tv = (
                    p.reshape(-1, 2, p.shape[-1])[:, 0] - p.reshape(-1, 2, p.shape[-1])[:, 1]
                ).abs().sum(-1) / 2
                arms[arm] = {
                    "distinct_count": int(distinct.sum()),
                    "distinct_mean_tv": float(tv[distinct].mean()) if distinct.any() else None,
                    "distinct_same_argmax": int(((pred[:, 0] == pred[:, 1]) & distinct).sum()),
                    "zero_target_probability": int((target == 0).sum()),
                    "wrong_accept": int(
                        ((p.max(-1).values >= 0.9) & ~torch.from_numpy(good.reshape(-1))).sum()
                    ),
                }
            results.append({"family": panel["family"], "depth": panel["depth"], "arms": arms})
    assert digest.hexdigest() == row["test_sha256"]
    return {"seed": seed, "mode": mode, "test_sha256": digest.hexdigest(), "panels": results}


def main():
    torch.set_num_threads(1)
    rows = json.loads((OUT / "results.json").read_text())
    results = [audit(row) for row in rows]
    (OUT / "audit.json").write_text(json.dumps(results, indent=2) + "\n")
    print("verified", len(results), "frozen weight files and all primary/swapped panel counts")


if __name__ == "__main__":
    main()
