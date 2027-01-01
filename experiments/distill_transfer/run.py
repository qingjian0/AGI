"""Compare replay with teacher distillation during domain adaptation."""

import json
from pathlib import Path

import torch
from torch.nn import functional as F

from agi_ai.auto_writer import AutoWriter
from agi_ai.core import graph, rules
from experiments.continual_stdlib.run import byte_score
from experiments.legal_transfer import run as legal
from experiments.partitioned_core.run import loss
from experiments.stdlib_joint.run import corpus, score

ROOT = Path(__file__).parent


def main():
    torch.set_num_threads(1)
    old, old_test, _ = corpus()
    new, held, hashes = legal.data()
    initial = json.loads(
        Path("experiments/continual_stdlib/joint_replay.json").read_text()
    )
    teacher = AutoWriter(24)
    teacher.load_state_dict({k: torch.tensor(v) for k, v in initial.items()})
    teacher.eval()
    sample = old[
        torch.randint(len(old), (8192,), generator=torch.Generator().manual_seed(555))
    ]
    rows = []
    for seed in (401, 402, 403):
        for mode in ("frozen", "joint", "distill"):
            model = AutoWriter(24)
            model.load_state_dict(teacher.state_dict())
            opt = torch.optim.Adam(model.parameters(), lr=0.003)
            torch.manual_seed(seed)
            curve = []
            for step in range(100):
                n = new[torch.randint(len(new), (48,))].long()
                o = old[torch.randint(len(old), (16,))].long()
                edges, nodes, kind = graph(32, 3)
                b = torch.arange(32)
                pos = torch.randint(4, (32,))
                g = (
                    edges,
                    nodes[b, pos],
                    kind,
                    nodes[b, (pos + 1).clamp_max(3)],
                    (pos == 3).float(),
                )
                r = rules(32)
                if mode == "frozen":
                    continue
                objective = 0.75 * loss(model, 0, n) + 0.25 * loss(model, 0, o)
                objective = objective + loss(model, 1, g) + loss(model, 2, r)
                if mode == "distill":
                    with torch.no_grad():
                        target = teacher.language(o[:, :-1]).softmax(-1)
                    model.task = 0
                    prediction = model.language(o[:, :-1]).log_softmax(-1)
                    objective = objective + F.kl_div(
                        prediction, target, reduction="batchmean"
                    )
                opt.zero_grad()
                objective.backward()
                opt.step()
                if step % 20 == 0:
                    curve.append(float(objective.detach()))
            metrics = score(model, old_test, 101)
            metrics["old_seen_bpb"] = byte_score(model, sample)
            metrics["legal"] = legal.evaluate(model, held)
            rows.append({"seed": seed, "mode": mode, "curve": curve, **metrics})
    (ROOT / "results.json").write_text(
        json.dumps({"source": hashes, "rows": rows}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
