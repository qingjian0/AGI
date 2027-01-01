"""Separate pointer failure from behavior-head failure under domain shifts."""

import json
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.comparison_transfer.run import ComparisonModel, evaluate, make_data


@torch.no_grad()
def oracle_score(model, data):
    ids, digits, roles, labels = data
    correct = 0
    for ix in torch.arange(len(ids)).split(64):
        _, z = model(ids[ix], digits[ix], roles[ix])
        correct += int((z.argmax(1) == labels[ix]).sum())
    return correct


def main():
    torch.set_num_threads(1)
    train = make_data(111, 4096, False)
    sets = {
        "in_domain": make_data(225, 512, False),
        "syntax_only": make_data(226, 512, True, noisy=False),
        "noise_only": make_data(227, 512, False, noisy=True),
        "combined": make_data(222, 512, True),
    }
    rows = []
    for seed in (51, 71, 89):
        torch.manual_seed(seed)
        model = ComparisonModel(True)
        opt = torch.optim.AdamW(model.parameters(), lr=0.003)
        for _ in range(600):
            pairs = torch.randint(len(train[0]) // 2, (32,)) * 2
            ix = torch.stack((pairs, pairs + 1), 1).flatten()
            ids, digits, roles, labels = (v[ix] for v in train)
            p, z = model(ids, digits)
            loss = F.cross_entropy(p.flatten(0, 1), roles.flatten()) + F.cross_entropy(z, labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
        rows.append(
            {
                "seed": seed,
                "sets": {
                    name: {**evaluate(model, data), "oracle_correct": oracle_score(model, data)}
                    for name, data in sets.items()
                },
            }
        )
    Path(__file__).with_name("diagnostics.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
