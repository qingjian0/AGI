"""Matched source-pretraining vs target-only composition, CPU NumPy."""

import itertools
import json
from pathlib import Path

import numpy as np

from agi_ai.relation_transfer import RelationLearner, pair_features

SEEDS = [13, 29, 47, 71, 101]
CANDIDATES = np.array(list(itertools.combinations(range(8), 2)))


def codebooks(seed):
    rng = np.random.default_rng(seed)
    bits = ((np.arange(256)[:, None] >> np.arange(8)) & 1).astype(float)
    bits = bits[rng.permutation(256)]
    return (
        bits[:80],
        bits[80:160],
        bits[160:],
        CANDIDATES[rng.integers(len(CANDIDATES))],
    )


def sample(rng, book, rule, n, target):
    pairs = book[rng.integers(len(book), size=(n, 2 if target else 1, 2))]
    labels = pair_features(pairs)[..., rule].astype(int).sum(-1) % 2
    y = labels[:, 0] ^ labels[:, 1] if target else labels[:, 0]
    return pairs, y


def hypotheses(pairs, target):
    x = pair_features(pairs)
    h = (x[..., CANDIDATES].sum(-1) % 2).astype(int)
    return h[:, 0] ^ h[:, 1] if target else h[:, 0]


def evaluate(m, data):
    p = m.predict(data[0], True)
    return int(((p >= 0.5) == data[1]).sum())


def main():
    rows = []
    weights = {}
    for seed in SEEDS:
        source, train, test, rule = codebooks(seed)
        rng = np.random.default_rng(seed + 10000)
        src = [sample(rng, source, rule, 16, False) for _ in range(150)]
        tar = [sample(rng, train, rule, 16, True) for _ in range(180)]
        held = sample(np.random.default_rng(seed + 90000), test, rule, 4096, True)
        support = np.ones(len(CANDIDATES), bool)
        for x, y in src:
            support &= (hypotheses(x, False) == y[:, None]).all(0)
        for arm in ("transfer", "unrelated", "fresh", "total"):
            m = RelationLearner(seed)
            if arm in ("transfer", "unrelated"):
                wrong = next(r for r in CANDIDATES if not np.intersect1d(r, rule).size)
                for x, y in src:
                    labels = (
                        y
                        if arm == "transfer"
                        else pair_features(x)[..., wrong].astype(int).sum(-1)[:, 0] % 2
                    )
                    m.step(x, labels, False)
                m.reset_optimizer()
            n = 180 if arm == "total" else 30
            for step in range(n + 1):
                if step in (0, 1, 5, 10, 30, 180):
                    legal = (
                        support.copy()
                        if arm == "transfer"
                        else np.ones(len(CANDIDATES), bool)
                    )
                    for x, y in tar[:step]:
                        legal &= (hypotheses(x, True) == y[:, None]).all(0)
                    assert legal.any()
                    pred = hypotheses(held[0], True)[:, legal].mean(1) >= 0.5
                    rows.append(
                        {
                            "seed": seed,
                            "arm": arm,
                            "target_updates": step,
                            "total_updates": step
                            + (150 if arm in ("transfer", "unrelated") else 0),
                            "correct": evaluate(m, held),
                            "analytic": int((pred == held[1]).sum()),
                            "source_rule": rule.tolist(),
                            "legal_hypotheses": int(legal.sum()),
                            "n": len(held[1]),
                        }
                    )
                if step < n:
                    m.step(*tar[step], True)
            if seed == SEEDS[0]:
                weights[arm] = [p.tolist() for p in m.parameters]
    out = Path(__file__).parent
    (out / "results.json").write_text(
        json.dumps(
            {
                "seeds": SEEDS,
                "params": 161,
                "batch": 16,
                "rows": rows,
                "source_steps": 150,
            },
            indent=2,
        )
        + "\n"
    )
    (out / "weights_seed13.json").write_text(json.dumps(weights) + "\n")


if __name__ == "__main__":
    main()
