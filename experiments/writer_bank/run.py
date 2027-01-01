"""Test task-specific write gates while preserving full-width shared reads."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from agi_ai.writer_core import WriterCore
from experiments.partitioned_core.run import evaluate, loss, samples


@torch.no_grad()
def extra_panels(model, seed):
    model.task = 0
    generator = torch.Generator().manual_seed(501000 + seed)
    scores = {}
    for name in ("raw_numeric.py", "cognition.py"):
        data = torch.tensor(list(Path("src/agi_ai", name).read_bytes()))
        indices = torch.randint(len(data) - 10, (1024,), generator=generator)
        windows = data.unfold(0, 11, 1)[indices]
        logits = model.language(windows[:, :-1])
        scores[name] = float(F.cross_entropy(logits, windows[:, -1]) / math.log(2))
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--width", type=int, default=24)
    parser.add_argument("--output", default="experiments/writer_bank/results.json")
    parser.add_argument("--weights-dir")
    args = parser.parse_args()
    if min(args.steps, args.seeds, args.batch, args.width) < 1:
        parser.error("positive settings required")
    torch.set_num_threads(1)
    start = perf_counter()
    rows = []
    for seed in range(args.seed_start, args.seed_start + args.seeds):
        records = samples(seed, args.steps, args.batch)
        for mode in ("base", "pooled", "task"):
            for tasks in ((0,), (1,), (2,), (0, 1, 2)):
                torch.manual_seed(seed)
                model = WriterCore(args.width, mode)
                opt = torch.optim.Adam(model.parameters(), lr=0.01)
                for record in records:
                    opt.zero_grad(set_to_none=True)
                    sum(loss(model, task, record[task]) for task in tasks).backward()
                    opt.step()
                row = {
                    "seed": seed, "mode": mode, "tasks": tasks,
                    "parameters": sum(p.numel() for p in model.parameters()),
                    "updates": args.steps, "examples_per_task": args.steps * args.batch,
                    **evaluate(model, seed),
                    "extra_bpb": extra_panels(model, seed),
                }
                if seed == args.seed_start and len(tasks) == 3 and args.weights_dir:
                    directory = Path(args.weights_dir)
                    directory.mkdir(parents=True, exist_ok=True)
                    weights = {k: v.tolist() for k, v in model.state_dict().items()}
                    (directory / (mode + ".json")).write_text(
                        json.dumps(weights, separators=(",", ":")) + "\n"
                    )
                rows.append(row)
                print(json.dumps(row, allow_nan=False), flush=True)
    paths = ("src/agi_ai/state.py", "src/agi_ai/capacity.py",
             "src/agi_ai/raw_numeric.py", "src/agi_ai/cognition.py",
             "src/agi_ai/writer_core.py",
             "src/agi_ai/core.py", "experiments/partitioned_core/run.py")
    result = {
        "config": vars(args), "torch": torch.__version__,
        "source_sha256": {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths},
        "seconds": perf_counter() - start, "rows": rows,
    }
    Path(args.output).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
