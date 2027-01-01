"""Compare a parsed, learned relational classifier on the same programs."""

import ast
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from experiments.behavior_joint.run import programs


def features(rows):
    result = []
    for row in rows:
        source = bytes(row.tolist()).decode()
        tree = ast.parse(source)
        cond = next(node for node in ast.walk(tree) if isinstance(node, ast.Compare))
        threshold = cond.comparators[0].value
        returns = [
            node.value for node in ast.walk(tree) if isinstance(node, ast.Return)
        ]
        if isinstance(returns[0], ast.IfExp):
            left, right = returns[0].body.value, returns[0].orelse.value
        else:
            branch = next(node for node in ast.walk(tree) if isinstance(node, ast.If))
            left = branch.body[0].value.value
            right = tree.body[0].body[-1].value.value
        x = int(source.split("# ")[-1].split("=")[-1])
        result.append([x, threshold, left, right])
    return F.one_hot(torch.tensor(result), 10).float().flatten(1)


def main():
    torch.set_num_threads(1)
    x, y = programs(111, 2048)
    held, labels = programs(222, 512, True)
    train, test = features(x), features(held)
    rows = []
    for seed in (51, 71, 89):
        torch.manual_seed(seed)
        model = nn.Sequential(
            nn.Linear(40, 128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.GELU(),
            nn.Linear(128, 2),
        )
        opt = torch.optim.Adam(model.parameters(), lr=0.003)
        for _ in range(1000):
            ids = torch.randint(len(train), (128,))
            loss = F.cross_entropy(model(train[ids]), y[ids])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            correct = model(test).argmax(1) == labels
            rows.append(
                {
                    "seed": seed,
                    "correct": int(correct.sum()),
                    "n": len(labels),
                    "both": int(correct.reshape(-1, 2).all(1).sum()),
                    "pairs": len(labels) // 2,
                }
            )
    Path(__file__).with_name("structured_results.json").write_text(
        json.dumps(rows, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
