"""Train on two syntax families and test an unseen branch assignment family."""

import json
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.structure_reader.constraints import constrained
from experiments.structure_reader.run import Reader, dataset, evaluate


def combine(datasets):
    length = max(d[0].size(1) for d in datasets)
    return tuple(
        torch.cat(
            [
                F.pad(d[i], (0, length - d[i].size(1)), value=0 if i == 0 else -1)
                if i < 2
                else d[i]
                for d in datasets
            ]
        )
        for i in range(4)
    )


def main():
    torch.set_num_threads(1)
    train = combine([dataset(111, 4096, False), dataset(112, 4096, True)])
    held = dataset(223, 1024, "branch")
    seen_style = dataset(224, 1024, True)
    rows = []
    for seed in (51, 71, 89):
        torch.manual_seed(seed)
        model = Reader()
        opt = torch.optim.AdamW(model.parameters(), lr=0.003)
        for _ in range(800):
            idx = torch.randint(len(train[0]), (64,))
            ids, digits, roles, labels = (v[idx] for v in train)
            p, z = model(ids, digits)
            loss = F.cross_entropy(p.flatten(0, 1), roles.flatten()) + F.cross_entropy(
                z, labels
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        rows.append(
            {
                "seed": seed,
                "seen_style": evaluate(model, seen_style),
                "held_branch": evaluate(model, held),
                "held_constrained": constrained(model, held),
            }
        )
    Path(__file__).with_name("transfer_results.json").write_text(
        json.dumps(rows, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
