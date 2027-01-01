"""Learn reliability from nine reports, then allocate independent inspections."""

import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

from agi_ai.bounded_chain import ChainMemory


def reports(rng, truth, regime):
    other = (truth + rng.randrange(1, 128)) % 128
    cut = rng.randrange(1, 9) if rng.random() < 0.25 else 0
    if regime == "late" and cut:
        cut = rng.choice([7, 8])
    shared = regime == "shared" and rng.random() < 0.05
    return tuple(
        other if ((t < cut) ^ (rng.random() < 0.1) or shared) else truth
        for t in range(9)
    )


def pattern(seq):
    return "".join("1" if x == seq[-1] else "0" for x in seq)


def fit():
    rng = Random(8100)
    counts = defaultdict(lambda: [1, 2])
    for _ in range(100000):
        seq = reports(rng, 0, "mixed")
        row = counts[pattern(seq)]
        row[0] += int(seq[-1] == 0)
        row[1] += 1
    return {key: a / b for key, (a, b) in counts.items()}


def predict(seq, model):
    p = model.get(pattern(seq), 0.5)
    alternative = next((x for x in seq if x != seq[-1]), seq[-1])
    return (seq[-1] if p >= 0.5 else alternative), min(p, 1 - p)


def solve(edges, start, priority, audit, budget):
    memory = ChainMemory()
    selected = set(priority[:budget])
    for key, value in enumerate(edges):
        memory.write(key, audit(key) if key in selected else value)
    return memory.walk(start, 0)


def main():
    model = fit()
    rows = []
    for seed in range(5):
        for depth in (12, 48, 96):
            for regime in ("mixed", "late", "shared"):
                rng = Random(900000 + seed * 1000 + depth)
                audit_rng = Random(555000 + seed * 1000 + depth)
                scores = defaultdict(Counter)
                for _ in range(60):
                    nodes = rng.sample(range(128), depth + 1)
                    truth = [rng.randrange(128) for _ in range(128)]
                    for i, node in enumerate(nodes):
                        truth[node] = nodes[min(i + 1, depth)]
                    obs = [reports(rng, v, regime) for v in truth]
                    predictions = [predict(seq, model) for seq in obs]
                    learned = [x for x, _ in predictions]
                    order = rng.sample(range(128), 128)
                    active = sorted(order, key=lambda k: -predictions[k][1])
                    majority = [Counter(seq).most_common(1)[0][0] for seq in obs]
                    arms = [
                        ("last", [s[-1] for s in obs], order, 0),
                        ("majority", majority, order, 0),
                        ("learned", learned, order, 0),
                    ]
                    for budget in (8, 32, 64):
                        arms.extend(
                            [
                                (f"random{budget}", learned, order, budget),
                                (f"active{budget}", learned, active, budget),
                            ]
                        )
                    noisy = [
                        (v + 1) % 128 if audit_rng.random() < 0.02 else v for v in truth
                    ]
                    arms.extend(
                        [
                            ("noisy_active32", learned, active, 32),
                            ("noisy_random32", learned, order, 32),
                        ]
                    )
                    for name, edges, priority, budget in arms:
                        source = noisy if name.startswith("noisy") else truth
                        answer = solve(
                            edges, nodes[0], priority, source.__getitem__, budget
                        )
                        outcome = (
                            "abstain"
                            if answer is None
                            else (
                                "correct" if answer == (nodes[-1], depth) else "wrong"
                            )
                        )
                        scores[name][outcome] += 1
                rows.append(
                    {"seed": seed, "depth": depth, "regime": regime, "scores": scores}
                )
    Path(__file__).with_name("results.json").write_text(
        json.dumps({"model": model, "rows": rows}, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
