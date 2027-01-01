"""Compare causal and whole-context write routing under the same network."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from agi_ai.core import graph
from experiments.partitioned_core.run import evaluate, loss, samples
from experiments.writer_capacity_next.model import ModeWriter


@torch.no_grad()
def shift_panel(model, seed):
    torch.manual_seed(800100 + seed)
    result = {}
    n = 256
    edges, nodes, kinds = graph(n, 6)
    for count in (0, 16, 48):
        # Sample unrelated keys excluding all observed graph input keys.
        # Same target graph and label for every distractor condition.
        forbidden = F.one_hot(edges[..., 0], 256).any(1)
        available = torch.rand(n, 256).masked_fill(forbidden, 2).argsort(1)
        distractors = torch.stack([available[:, :count], torch.randint(256, (n, count))], 2)
        pairs = torch.cat([edges, distractors], 1)
        order = torch.rand(n, pairs.size(1)).argsort(1)
        pairs = pairs[torch.arange(n)[:, None], order]
        state = model.encode(pairs)
        z, _ = model.edge(state, nodes[:, 0], kinds)
        result[f"graph_distractors_{count}"] = int((z.argmax(1) == nodes[:, 1]).sum())
    # Train uses ten context bytes only; hold out entire file and longer contexts.
    data = torch.tensor(list(Path("src/agi_ai/cognition.py").read_bytes()))
    for width in (10, 32, 64):
        starts = torch.randint(len(data) - 64, (512,))
        windows = data.unfold(0, width + 1, 1)[starts]
        result[f"bpb_{width}"] = float(F.cross_entropy(
            model.language(windows[:, :-1]), windows[:, -1]) / math.log(2))
    # Same held episode, ask whether later unrelated observations change prior rates.
    base = edges[:, :4]
    tail = edges[:, 4:]
    prior = model.probabilities(base)
    extended = model.probabilities(torch.cat([base, tail], 1))[:, :4]
    result["max_future_route_change"] = float((prior - extended).abs().max())
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=75)
    ap.add_argument("--output", default="experiments/writer_capacity_next/results.json")
    args = ap.parse_args()
    torch.set_num_threads(1)
    rows = []
    start = perf_counter()
    for seed in (53, 67, 79):
        records = samples(seed, args.steps, 32)
        for context in ("whole", "prefix", "local"):
            torch.manual_seed(seed)
            model = ModeWriter(24, context)
            optimizer = torch.optim.Adam(model.parameters(), lr=.01)
            for record in records:
                optimizer.zero_grad(set_to_none=True)
                sum(loss(model, task, record[task]) for task in range(3)).backward()
                optimizer.step()
            row = {"seed": seed, "context": context, "updates": args.steps,
                   "parameters": sum(p.numel() for p in model.parameters()),
                   **evaluate(model, seed), **shift_panel(model, seed)}
            print(json.dumps(row), flush=True)
            rows.append(row)
    source = ("experiments/writer_capacity_next/model.py", "src/agi_ai/auto_writer.py",
              "src/agi_ai/state.py", "src/agi_ai/core.py", "src/agi_ai/cognition.py",
              "experiments/partitioned_core/run.py", "experiments/writer_capacity_next/run.py")
    Path(args.output).write_text(json.dumps({
        "rows": rows, "steps": args.steps, "torch": torch.__version__,
        "state_bytes": 24 * 24 * 4, "seconds": perf_counter() - start,
        "source_sha256": {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in source},
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
