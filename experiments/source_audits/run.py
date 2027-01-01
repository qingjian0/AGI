"""Compare source-aware aggregation and audit allocation on paired chains."""
import json
from collections import Counter
from pathlib import Path
from random import Random

from agi_ai.bounded_chain import ChainMemory


def aggregate(groups, balanced):
    if balanced:
        votes = [Counter(g).most_common(1)[0][0] for g in groups]
    else:
        votes = [v for group in groups for v in group]
    counts = Counter(votes)
    ranked = counts.most_common()
    return ranked[0][0], 1 - ranked[0][1] / len(votes)


def episode(rng, depth, regime):
    nodes = rng.sample(range(128), depth + 1)
    truth = [rng.randrange(128) for _ in range(128)]
    for i, node in enumerate(nodes):
        truth[node] = nodes[min(i + 1, depth)]
    reports = []
    for value in truth:
        wrong = (value + rng.randrange(1, 128)) % 128
        common = rng.random() < 0.12
        groups = []
        for size in (7, 1, 1):
            group_error = rng.random() < 0.12
            if regime == "independent":
                group = [wrong if rng.random() < 0.12 else value for _ in range(size)]
            else:
                group = [wrong if common or group_error else value] * size
            groups.append(group)
        reports.append(groups)
    return nodes, truth, reports


def evaluate(nodes, truth, reports, balanced, budget, independent_audit, rng):
    predictions = [aggregate(groups, balanced) for groups in reports]
    priority = sorted(range(128), key=lambda i: (-predictions[i][1], rng.random()))
    selected = set(priority[:budget])
    shared_bad = rng.random() < 0.12
    memory = ChainMemory()
    for key, (value, _) in enumerate(predictions):
        if key in selected:
            bad = rng.random() < 0.12 if independent_audit else shared_bad
            value = (truth[key] + 1) % 128 if bad else truth[key]
        memory.write(key, value)
    answer = memory.walk(nodes[0], 0)
    return 2 if answer is None else int(answer != (nodes[-1], len(nodes) - 1))


def main():
    rows = []
    for seed in range(5):
        for depth in (12, 48, 96):
            for regime in ("independent", "grouped"):
                rng = Random(97000 + seed * 1000 + depth)
                scores = {}
                for _ in range(60):
                    nodes, truth, reports = episode(rng, depth, regime)
                    for balanced in (False, True):
                        for budget in (0, 16, 32, 64):
                            for independent in (False, True):
                                name = f"{balanced}/{budget}/{independent}"
                                counts = scores.setdefault(name, [0, 0, 0])
                                result = evaluate(nodes, truth, reports, balanced, budget,
                                                  independent, Random(rng.getrandbits(64)))
                                counts[result] += 1
                rows.append({"seed": seed, "depth": depth, "regime": regime, "scores": scores})
    Path(__file__).with_name("results.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
