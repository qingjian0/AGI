"""Fixed-budget confidence with shared channel errors, synthetic stress."""

import json

import numpy as np
from scipy.stats import beta, binom


def upper_bound(x, n, alpha=0.002):
    x = np.asarray(x)
    return np.where(x == n, 1.0, beta.ppf(1 - alpha, x + 1, n - x))


def disagreement_upper(x, n):
    u = upper_bound(x, n)
    return np.where(u >= 0.5, 0.5, (1 - np.sqrt(np.maximum(0, 1 - 2 * u))) / 2)


def threshold(p, n, dimensions=93, alpha=0.008):
    k = np.arange(n // 2 + 1, n + 1)
    valid = (p[:, None] < 0.5) & (binom.sf(k[None] - 1, n, p[:, None]) <= alpha / dimensions)
    return np.where(valid.any(1), k[valid.argmax(1)], n + 1)


def run():
    rows = []
    n, d, m, worlds = 64, 93, 512, 2000
    for seed in range(5):
        for c in (0.0, 0.1, 0.2, 0.4):
            rng = np.random.default_rng(8200 + seed)
            p = 0.05
            marginal = c + p - 2 * c * p
            disagreement = rng.binomial(m, 2 * p * (1 - p), worlds)
            anchored = rng.binomial(m, marginal, worlds)
            bounds = {
                "disagreement": disagreement_upper(disagreement, m),
                "anchored": upper_bound(anchored, m),
            }
            for persistence in ("iid", "persistent"):
                if persistence == "iid":
                    faults = rng.binomial(n, marginal, size=(worlds, d))
                else:
                    shared = rng.random((worlds, d)) < c
                    private = rng.binomial(n, p, size=(worlds, d))
                    faults = np.where(shared, n - private, private)
                for name, bound in bounds.items():
                    k = threshold(bound, n, d)
                    good = n - faults >= k[:, None]
                    bad = faults >= k[:, None]
                    arms = [(name, good, bad)]
                    if name == "anchored":
                        k_robust = np.maximum(n // 2 + 1, np.ceil(n * bound * d / 0.008))
                        arms.append(
                            (
                                "anchored_markov",
                                n - faults >= k_robust[:, None],
                                faults >= k_robust[:, None],
                            )
                        )
                    for arm, g, b in arms:
                        rows.append(
                            {
                                "seed": seed,
                                "common": c,
                                "private": p,
                                "regime": persistence,
                                "method": arm,
                                "worlds": worlds,
                                "queries_per_world": 2 * m + d * n,
                                "mean_upper": float(bound.mean()),
                                "underbound": int((bound < marginal).sum()),
                                "complete_correct": int(g.all(1).sum()),
                                "any_wrong_world": int(b.any(1).sum()),
                                "complete_accepted": int((g | b).all(1).sum()),
                                "accepted": int((g | b).sum()),
                                "wrong": int(b.sum()),
                            }
                        )
    return rows


if __name__ == "__main__":
    print(json.dumps(run()))
