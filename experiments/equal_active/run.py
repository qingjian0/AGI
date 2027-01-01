"""Separate task routing from active-state dimension on the existing Core."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from experiments.partitioned_core.run import RoutedCore, evaluate, loss, samples


class EqualActiveCore(RoutedCore):
    def __init__(self, width, mode):
        if mode not in ("full", "fixed", "routed"):
            raise ValueError("unknown mode")
        super().__init__(width, partitioned=mode != "full")
        self.mode = mode

    def vectors(self):
        if self.mode != "fixed":
            return super().vectors()
        # Keep the task for its head, but use the same coordinates for all tasks.
        task = self.task
        try:
            self.task = 0
            return super().vectors()
        finally:
            self.task = task


def writer_cosines(model, losses):
    params = list(model.write.parameters()) + list(model.score.parameters())
    vectors = []
    for item in losses:
        gradients = torch.autograd.grad(item, params, retain_graph=True, allow_unused=True)
        vectors.append(torch.cat([
            (g if g is not None else torch.zeros_like(p)).reshape(-1)
            for g, p in zip(gradients, params, strict=True)
        ]))
    return [float(F.cosine_similarity(vectors[i], vectors[j], dim=0))
            for i, j in ((0, 1), (0, 2), (1, 2))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--width", type=int, default=24)
    parser.add_argument("--output", default="experiments/equal_active/results.json")
    parser.add_argument("--weights-dir")
    args = parser.parse_args()
    if args.width % 4 or min(args.steps, args.seeds, args.batch, args.width) < 1:
        parser.error("positive settings and width divisible by four required")
    torch.set_num_threads(1)
    start = perf_counter()
    rows = []
    for seed in range(args.seeds):
        records = samples(seed, args.steps, args.batch)
        for mode in ("full", "fixed", "routed"):
            for tasks in ((0,), (1,), (2,), (0, 1, 2)):
                torch.manual_seed(seed)
                model = EqualActiveCore(args.width, mode)
                opt = torch.optim.Adam(model.parameters(), lr=0.01)
                cosines = []
                for step, record in enumerate(records):
                    opt.zero_grad(set_to_none=True)
                    losses = [loss(model, task, record[task]) for task in tasks]
                    if len(tasks) == 3 and step % 10 == 0:
                        cosines.append(writer_cosines(model, losses))
                    sum(losses).backward()
                    opt.step()
                row = {
                    "seed": seed, "mode": mode, "tasks": tasks,
                    "parameters": sum(p.numel() for p in model.parameters()),
                    "updates": args.steps, "examples_per_task": args.steps * args.batch,
                    **evaluate(model, seed),
                }
                if cosines:
                    row["writer_cosine_mean"] = torch.tensor(cosines).mean(0).tolist()
                    row["writer_cosine_negative_fraction"] = (
                        (torch.tensor(cosines) < 0).float().mean(0).tolist()
                    )
                if seed == 0 and len(tasks) == 3 and args.weights_dir:
                    directory = Path(args.weights_dir)
                    directory.mkdir(parents=True, exist_ok=True)
                    weights = {k: v.tolist() for k, v in model.state_dict().items()}
                    (directory / (mode + ".json")).write_text(
                        json.dumps(weights, separators=(",", ":")) + "\n"
                    )
                rows.append(row)
                print(json.dumps(row, allow_nan=False), flush=True)
    paths = ("src/agi_ai/state.py", "src/agi_ai/capacity.py",
             "src/agi_ai/core.py", "experiments/partitioned_core/run.py")
    result = {
        "config": vars(args), "torch": torch.__version__,
        "source_sha256": {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths},
        "seconds": perf_counter() - start, "rows": rows,
    }
    Path(args.output).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
