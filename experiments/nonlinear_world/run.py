"""Learn hidden nonlinear transitions from chronologically ordered support records."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from agi_ai.nonlinear_world import TransitionLearner

BITS = (np.arange(16)[:, None] >> np.arange(4)) & 1


def family(pairs):
    result = []
    for a, b in pairs:
        x, y = BITS[:, a], BITS[:, b]
        result += [x ^ y, x & y, x | y]
    return np.array(result)


TRAIN = family([(0, 1), (0, 2), (0, 3)])
HOLD = family([(1, 2), (1, 3), (2, 3)])
TRIPLE = np.array([BITS[:, ids].sum(1) % 2 for ids in itertools.combinations(range(4), 3)])
WIDE = np.unique(np.concatenate([TRAIN, HOLD, TRIPLE]), axis=0)


def episodes(rng, n, rules, switch=True, paired=False):
    first = rules[rng.integers(len(rules), size=n)]
    current = rules[rng.integers(len(rules), size=n)]
    if switch is None:
        changed = rng.random(n) < 0.5
    else:
        changed = np.full(n, switch)
    first = np.where(changed[:, None], first, current)
    if paired:
        q = rng.integers(16, size=n)
        q2 = q ^ (1 << rng.integers(4, size=n))
        ranks = rng.random((n, 16))
        ranks[np.arange(n), q] = 2
        ranks[np.arange(n), q2] = 3
        idx = np.concatenate([ranks.argsort(1)[:, :10], q[:, None]], 1)
    else:
        idx = rng.random((n, 16)).argsort(1)[:, :11]
    old = np.take_along_axis(first, idx[:, :4], 1)
    new = np.take_along_axis(current, idx[:, 4:10], 1)
    labels = np.concatenate([old, new], 1)
    records = np.concatenate([BITS[idx[:, :10]], labels[..., None]], 2)
    y = current[np.arange(n), idx[:, -1]]
    if paired:
        return records, BITS[idx[:, -1]], y, idx, labels, q2, current[np.arange(n), q2]
    return records, BITS[idx[:, -1]], y, idx, labels


def analytic(idx, labels, rules):
    # Known hypothesis library; latest six observations; no query label.
    observed = rules[:, idx[:, 4:10]].transpose(1, 0, 2)
    matches = (observed == labels[:, None, 4:]).all(2)
    n = matches.sum(1)
    target = rules[:, idx[:, -1]].T
    probs = (matches * target).sum(1) / np.maximum(n, 1)
    return np.where(n > 0, probs, 0.5), n > 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--out", type=Path, default=Path("experiments/nonlinear_world"))
    args = p.parse_args()
    rows, weights, pairs = [], {}, []
    for seed in [13, 29, 47, 71, 101]:
        models = {
            name: TransitionLearner(seed, rel)
            for name, rel in [("flat", False), ("relational", True)]
        }
        rng = np.random.default_rng(seed + 100)
        for _ in range(args.steps):
            rec, q, y, _, _ = episodes(rng, 64, TRAIN, None)
            for m in models.values():
                m.step(rec, q, y)
        for label, rules in [("seen", TRAIN), ("held_pair", HOLD), ("held_triple", TRIPLE)]:
            for switch in [False, True]:
                rec, q, y, idx, labels = episodes(
                    np.random.default_rng(25000 + seed), 2048, rules, switch
                )
                scores = {name: m.predict(rec, q) for name, m in models.items()}
                narrow, valid = analytic(idx, labels, TRAIN)
                wide, valid2 = analytic(idx, labels, WIDE)
                scores.update(
                    analytic_train=narrow, analytic_wide=wide, recent_mean=labels[:, 4:].mean(1)
                )
                for name, pred in scores.items():
                    rows.append(
                        {
                            "seed": seed,
                            "regime": label,
                            "switch": switch,
                            "arm": name,
                            "n": len(y),
                            "correct": int(((pred >= 0.5) == y).sum()),
                            "brier": float(np.mean((pred - y) ** 2)),
                            "coverage": float(valid.mean())
                            if name == "analytic_train"
                            else float(valid2.mean())
                            if name == "analytic_wide"
                            else 1.0,
                        }
                    )
        for label, rules in [("seen", TRAIN), ("held_pair", HOLD), ("held_triple", TRIPLE)]:
            rec, q, y, idx, labels, q2, y2 = episodes(
                np.random.default_rng(35000 + seed), 2048, rules, True, paired=True
            )
            idx2 = idx.copy()
            idx2[:, -1] = q2
            pred1 = {name: m.predict(rec, q) for name, m in models.items()}
            pred2 = {name: m.predict(rec, BITS[q2]) for name, m in models.items()}
            pred1["analytic_wide"] = analytic(idx, labels, WIDE)[0]
            pred2["analytic_wide"] = analytic(idx2, labels, WIDE)[0]
            for name, prob in pred1.items():
                p1, p2 = prob >= 0.5, pred2[name] >= 0.5
                changed = y != y2
                pairs.append(
                    {
                        "seed": seed,
                        "regime": label,
                        "arm": name,
                        "n": len(y),
                        "both_correct": int(((p1 == y) & (p2 == y2)).sum()),
                        "changed_count": int(changed.sum()),
                        "changed_both": int(((p1 == y) & (p2 == y2) & changed).sum()),
                    }
                )
        if seed == 13:
            for name, m in models.items():
                for i, x in enumerate(m.weights + m.biases):
                    weights[f"{name}_{i}"] = x
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "weights_seed13.npz", **weights)
    (args.out / "results.json").write_text(
        json.dumps(
            {
                "source_head": "ff3e725ad9c1e2cedd546437ec5cd68c48e27c04",
                "seeds": [13, 29, 47, 71, 101],
                "steps": args.steps,
                "batch": 64,
                "params": {name: m.params for name, m in models.items()},
                "rows": rows,
                "counterfactual_pairs": pairs,
            },
            indent=2,
        )
        + "\n"
    )
    for label in ["seen", "held_pair", "held_triple"]:
        for switch in [False, True]:
            print(
                label,
                switch,
                {
                    arm: round(
                        sum(
                            r["correct"]
                            for r in rows
                            if r["regime"] == label and r["switch"] == switch and r["arm"] == arm
                        )
                        / 10240,
                        4,
                    )
                    for arm in scores
                },
            )
    print({name: m.params for name, m in models.items()})


if __name__ == "__main__":
    main()
