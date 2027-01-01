"""Five-seed paired learned-composition study with disjoint object codes."""

import itertools
import json
from pathlib import Path

import numpy as np

from agi_ai.learned_composition import FIXED, CompositionLearner
from agi_ai.relation_transfer import pair_features

SEEDS = (13, 29, 47, 71, 101)
CANDIDATES = np.array(list(itertools.combinations(range(8), 2)))


def codebooks(seed):
    rng = np.random.default_rng(seed)
    bits = ((np.arange(256)[:, None] >> np.arange(8)) & 1).astype(float)
    bits = bits[rng.permutation(256)]
    rule = CANDIDATES[rng.integers(len(CANDIDATES))]
    wrong = next(r for r in CANDIDATES if not np.intersect1d(r, rule).size)
    return bits[:80], bits[80:160], bits[160:], rule, wrong


def sample(rng, book, rule, n, target):
    pairs = book[rng.integers(len(book), size=(n, 2 if target else 1, 2))]
    labels = pair_features(pairs)[..., rule].astype(int).sum(-1) % 2
    ops = rng.integers(3, size=n) if target else None
    return (
        pairs,
        (FIXED[ops, 2 * labels[:, 0] + labels[:, 1]].astype(int) if target else labels[:, 0]),
        ops,
    )


def evaluate(m, held):
    x, y, ops = held
    correct = (m.predict(x, ops) >= 0.5) == y
    return [int(correct.sum())] + [int(correct[ops == j].sum()) for j in range(3)]


def run():
    rows = []
    weights = {}
    for seed in SEEDS:
        source, train, test, rule, wrong = codebooks(seed)
        rng = np.random.default_rng(seed + 10000)
        src = [sample(rng, source, rule, 16, False) for _ in range(150)]
        tar = [sample(rng, train, rule, 32, True) for _ in range(180)]
        held = sample(np.random.default_rng(seed + 90000), test, rule, 4096, True)
        shifted = sample(np.random.default_rng(seed + 91000), test, wrong, 4096, True)
        counts = [int((held[2] == i).sum()) for i in range(3)]
        legal = np.ones(len(CANDIDATES), bool)
        analytic = {}
        for step in range(181):
            if step in (0, 1, 5, 10, 30, 180):
                h = pair_features(held[0])[..., CANDIDATES].astype(int).sum(-1) % 2
                pred = FIXED[held[2][:, None], 2 * h[:, 0] + h[:, 1]][:, legal].mean(1) >= 0.5
                analytic[step] = int((pred == held[1]).sum())
            if step < 180:
                x, y, ops = tar[step]
                h = pair_features(x)[..., CANDIDATES].astype(int).sum(-1) % 2
                legal &= (FIXED[ops[:, None], 2 * h[:, 0] + h[:, 1]] == y[:, None]).all(0)
        for arm in ("related", "unrelated", "fresh", "total", "given_composition"):
            m = CompositionLearner(seed, fixed=arm == "given_composition")
            pre = arm in ("related", "unrelated", "given_composition")
            if pre:
                for x, y, _ in src:
                    if arm == "unrelated":
                        y = pair_features(x)[..., wrong].astype(int).sum(-1)[:, 0] % 2
                    m.step(x, y)
                m.reset_optimizer()
            n = 180 if arm == "total" else 30
            for step in range(n + 1):
                if step in (0, 1, 5, 10, 30, 180):
                    rows.append(
                        {
                            "seed": seed,
                            "arm": arm,
                            "target_updates": step,
                            "total_updates": step + 150 * pre,
                            "correct": evaluate(m, held),
                            "shifted_correct": evaluate(m, shifted)[0],
                            "n": len(held[1]),
                            "op_counts": counts,
                            "analytic_known_family": analytic[step],
                            "truth_table": m.parameters[-1].tolist(),
                        }
                    )
                if step < n:
                    m.step(*tar[step])
            if seed == SEEDS[0]:
                weights[arm] = [p.tolist() for p in m.parameters]
    return {
        "seeds": SEEDS,
        "parameters": 173,
        "source_steps": 150,
        "source_batch": 16,
        "target_batch": 32,
        "rows": rows,
        "weights_seed13": weights,
    }


if __name__ == "__main__":
    r = run()
    out = Path(__file__).parent
    (out / "results.json").write_text(json.dumps(r, indent=2) + "\n")
