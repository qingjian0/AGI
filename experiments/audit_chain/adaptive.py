"""Compare path-directed verification with global ranking."""
import json
from pathlib import Path
from random import Random

from experiments.audit_chain.run import fit, predict, reports, solve


def directed(values, uncertainty, start, audit, budget):
    values = list(values)
    checked = set()
    node = start
    seen = set()
    for _ in range(128):
        if node in seen:
            break
        seen.add(node)
        if len(checked) < budget and uncertainty[node] > 0:
            values[node] = audit(node)
            checked.add(node)
        nxt = values[node]
        if nxt == node:
            break
        node = nxt
    return solve(values, start, [], audit, 0), len(checked)


def main():
    model = fit()
    rows = []
    for seed in range(5):
        for depth in (12, 48, 96):
            for regime in ("mixed", "late", "shared"):
                rng = Random(440000 + seed * 1000 + depth)
                scores = {name: [0, 0, 0, 0] for name in ("global32", "path32", "path64")}
                for _ in range(60):
                    nodes = rng.sample(range(128), depth + 1)
                    truth = [rng.randrange(128) for _ in range(128)]
                    for i, node in enumerate(nodes):
                        truth[node] = nodes[min(i + 1, depth)]
                    predictions = [predict(reports(rng, v, regime), model) for v in truth]
                    values, uncertainty = zip(*predictions, strict=True)
                    ranking = sorted(range(128), key=lambda k: -uncertainty[k])
                    for name, budget in (("global32", 32), ("path32", 32), ("path64", 64)):
                        if name == "global32":
                            result = solve(values, nodes[0], ranking, truth.__getitem__, budget)
                            used = budget
                        else:
                            result, used = directed(values, uncertainty, nodes[0], truth.__getitem__, budget)
                        index = 2 if result is None else int(result != (nodes[-1], depth))
                        scores[name][index] += 1
                        scores[name][3] += used
                rows.append({"seed": seed, "depth": depth, "regime": regime, "scores": scores})
    Path(__file__).with_name("adaptive_results.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
