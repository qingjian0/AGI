"""Matched-budget heterogeneous memory episodes."""

import json
import subprocess

import numpy as np

from agi_ai.adaptive_memory import AdaptiveMemory


def episodes(rng, n, low, high, noise=0.0, support=3):
    symbols = np.argsort(rng.random((n, high - low)), axis=1)[:, :18] + low
    keys = symbols[:, :6]
    vals = symbols[:, 6:].reshape(n, 6, 2)
    records = np.stack((np.repeat(keys, 2, axis=1), vals.reshape(n, 12)), axis=2)
    records = records[np.arange(n)[:, None], rng.random((n, 12)).argsort(1)]
    key_rows = records[:, :, 0][:, None] == keys[:, :, None]
    first = key_rows.argmax(2)
    last = 11 - key_rows[:, :, ::-1].argmax(2)
    a = records[np.arange(n)[:, None], first, 1]
    b = records[np.arange(n)[:, None], last, 1]
    mode = rng.integers(2, size=n)
    order = rng.random((n, 6)).argsort(1)[:, : support + 1]
    queries = keys[np.arange(n)[:, None], order]
    aa = a[np.arange(n)[:, None], order]
    bb = b[np.arange(n)[:, None], order]
    y = np.where(mode[:, None] == 0, aa, bb)
    corrupt = rng.random((n, support)) < noise
    y[:, :support] = np.where(
        corrupt, np.where(mode[:, None] == 0, bb, aa)[:, :support], y[:, :support]
    )
    return records, queries, y, aa, bb


def run():
    rows = []
    weights = []
    for seed in [13, 29, 47, 71, 101]:
        m = AdaptiveMemory(seed=seed)
        ctrl = AdaptiveMemory(seed=seed)
        noisy = AdaptiveMemory(seed=seed)
        rng = np.random.default_rng(seed + 100)
        noisy_rng = np.random.default_rng(seed + 100)
        for _ in range(600):
            rec, q, y, _, _ = episodes(rng, 128, 0, 128)
            m.train_step(rec, q, y, 3)
            ctrl.train_step(rec, q[:, -1:], y[:, -1:], 0)
            nr, nq, ny, _, _ = episodes(noisy_rng, 128, 0, 128, noise=0.2)
            noisy.train_step(nr, nq, ny, 3)
        for codebook, lo, hi in [("iid", 0, 128), ("held", 128, 256)]:
            for noise in [0.0, 0.2, 0.4]:
                rec, q, y, a, b = episodes(np.random.default_rng(seed + 10000), 2048, lo, hi, noise)
                choices = (y[:, :3] == a[:, :3]).sum(1) > 1
                truth = y[:, -1]
                pred = m.predict(rec, q, y[:, :3])
                no_demo = ctrl.predict(rec, q[:, -1:], y[:, :0])
                rows.append(
                    {
                        "seed": seed,
                        "codebook": codebook,
                        "noise": noise,
                        "accuracy": int((pred == truth).sum()),
                        "noisy_training": int((noisy.predict(rec, q, y[:, :3]) == truth).sum()),
                        "no_demo": int((no_demo == truth).sum()),
                        "recent": int((b[:, -1] == truth).sum()),
                        "early": int((a[:, -1] == truth).sum()),
                        "analytic": int((np.where(choices, a[:, -1], b[:, -1]) == truth).sum()),
                        "n": 2048,
                    }
                )
        weights.append(
            {
                "seed": seed,
                "weights": m.weights.tolist(),
                "log_beta": m.log_beta,
                "control_weights": ctrl.weights.tolist(),
                "control_log_beta": ctrl.log_beta,
                "noisy_weights": noisy.weights.tolist(),
                "noisy_log_beta": noisy.log_beta,
            }
        )
    return {
        "rows": rows,
        "weights": weights,
        "seeds": [13, 29, 47, 71, 101],
        "updates_per_arm_seed": 600,
        "batch": 128,
        "parameters": 25,
        "raw_records": 12,
        "source_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
