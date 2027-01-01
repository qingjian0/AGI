"""Test a lower auxiliary byte-loss weight on the paired behavior task."""

import json
import sysconfig
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.behavior_joint.run import Behavior, evaluate, programs


def main():
    torch.set_num_threads(1)
    x, y = programs(111, 2048)
    held, labels = programs(222, 512, True)
    root = Path(sysconfig.get_path("stdlib"))
    train = torch.tensor(list((root / "ast.py").read_bytes())).unfold(0, 11, 1)
    test = torch.tensor(list((root / "csv.py").read_bytes())).unfold(0, 11, 1)
    # Deterministic evenly spaced held-out windows from a different source file.
    test = test[:: max(1, len(test) // 1024)][:1024]
    rows = []
    for seed in (51, 71, 89):
        torch.manual_seed(seed)
        model = Behavior()
        opt = torch.optim.Adam(model.parameters(), lr=0.003)
        for _ in range(300):
            ids = torch.randint(len(x) // 2, (16,)) * 2
            ids = torch.stack((ids, ids + 1), 1).flatten()
            w = train[torch.randint(len(train), (32,))]
            model.core.task = 0
            loss = F.cross_entropy(model(x[ids]), y[ids])
            loss = loss + 0.05 * F.cross_entropy(
                model.core.language(w[:, :-1]), w[:, -1]
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            bpb = (
                sum(
                    float(
                        F.cross_entropy(
                            model.core.language(w[:, :-1]), w[:, -1], reduction="sum"
                        )
                    )
                    for w in test.split(32)
                )
                / len(test)
                / __import__("math").log(2)
            )
        rows.append(
            {
                "seed": seed,
                "byte_weight": 0.05,
                "held_bpb": bpb,
                **evaluate(model, held, labels, False),
            }
        )
    Path(__file__).with_name("weighted_results.json").write_text(
        json.dumps(rows, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
