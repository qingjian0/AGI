"""Train complementary syntax forms while holding out if/else assignments."""

import json
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.comparison_transfer.diagnose import oracle_score
from experiments.comparison_transfer.run import ComparisonModel, evaluate, make_data
from experiments.structure_reader.transfer import combine


def main():
    torch.set_num_threads(1)
    train = combine([make_data(111, 2048, False), make_data(113, 2048, False, augmented=True)])
    held = make_data(222, 512, True)
    rows = []
    for seed in (51, 71, 89):
        torch.manual_seed(seed)
        model = ComparisonModel(True)
        opt = torch.optim.AdamW(model.parameters(), lr=0.003)
        for _ in range(800):
            pairs = torch.randint(len(train[0]) // 2, (32,)) * 2
            ix = torch.stack((pairs, pairs + 1), 1).flatten()
            ids, digits, roles, labels = (v[ix] for v in train)
            p, z = model(ids, digits)
            loss = F.cross_entropy(p.flatten(0, 1), roles.flatten()) + F.cross_entropy(z, labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
        rows.append(
            {"seed": seed, **evaluate(model, held), "oracle_correct": oracle_score(model, held)}
        )
    Path(__file__).with_name("compose_results.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
