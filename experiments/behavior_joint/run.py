"""Train a shared Core on paired branch behavior and byte prediction."""

import json
import random
import sysconfig
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from agi_ai.auto_writer import AutoWriter

ROOT = Path(__file__).parent


def programs(seed, count, held=False):
    rng = random.Random(seed)
    xs, ys = [], []
    for _ in range(count):
        x, threshold = rng.sample(range(10), 2)
        a, b = rng.sample(range(10), 2)
        while a % 2 == b % 2:
            a, b = rng.sample(range(10), 2)
        for left, right in ((a, b), (b, a)):
            if held:
                source = f"def f(value):\n return {left} if value < {threshold} else {right}\n# value={x}\n"
            else:
                source = f"def f(x):\n if x < {threshold}:\n  return {left}\n return {right}\n# x={x}\n"
            namespace = {}
            exec(compile(source, "<generated>", "exec"), namespace)  # noqa: S102
            label = namespace["f"](x) % 2
            raw = source.encode()
            xs.append(list(raw.ljust(96, b" ")))
            ys.append(label)
    return torch.tensor(xs), torch.tensor(ys)


class Behavior(nn.Module):
    def __init__(self):
        super().__init__()
        self.core = AutoWriter(24)
        self.head = nn.Sequential(nn.Linear(24 * 24, 64), nn.GELU(), nn.Linear(64, 2))

    def forward(self, x, sort=False):
        if sort:
            x = x.sort(1).values
        state = self.core.encode(x.unfold(1, 2, 1))
        return self.head(state.flatten(1))


@torch.no_grad()
def evaluate(m, x, y, sort):
    pred = torch.cat([m(v, sort).argmax(1) for v in x.split(64)])
    correct = pred == y
    return {
        "correct": int(correct.sum()),
        "n": len(y),
        "both": int(correct.reshape(-1, 2).all(1).sum()),
        "pairs": len(y) // 2,
    }


def main():
    torch.set_num_threads(1)
    train_x, train_y = programs(111, 2048)
    held_x, held_y = programs(222, 512, True)
    seen = {bytes(x.tolist()) for x in train_x}
    keep = [
        i
        for i in range(0, len(held_x), 2)
        if all(bytes(x.tolist()) not in seen for x in held_x[i : i + 2])
    ]
    indices = torch.tensor([j for i in keep for j in (i, i + 1)])
    held_x, held_y = held_x[indices], held_y[indices]
    raw = (Path(sysconfig.get_path("stdlib")) / "ast.py").read_bytes()
    data = torch.tensor(list(raw)).unfold(0, 11, 1)
    rows = []
    for seed in (51, 71, 89):
        for mode in ("behavior", "joint", "sorted"):
            torch.manual_seed(seed)
            m = Behavior()
            opt = torch.optim.Adam(m.parameters(), lr=0.003)
            curve = []
            for step in range(300):
                # Keep pairs together in every minibatch.
                idx = torch.randint(len(train_x) // 2, (16,)) * 2
                idx = torch.stack((idx, idx + 1), 1).flatten()
                objective = F.cross_entropy(
                    m(train_x[idx], mode == "sorted"), train_y[idx]
                )
                if mode == "joint":
                    w = data[torch.randint(len(data), (32,))]
                    m.core.task = 0
                    objective = objective + F.cross_entropy(
                        m.core.language(w[:, :-1]), w[:, -1]
                    )
                opt.zero_grad()
                objective.backward()
                opt.step()
                if step % 50 == 0:
                    curve.append(float(objective.detach()))
            rows.append(
                {
                    "seed": seed,
                    "mode": mode,
                    "curve": curve,
                    **evaluate(m, held_x, held_y, mode == "sorted"),
                }
            )
    (ROOT / "results.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
