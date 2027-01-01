"""Test task-label-free routing of shared memory write gates."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
from time import perf_counter

import torch

from agi_ai.auto_writer import AutoWriter
from agi_ai.writer_core import WriterCore
from experiments.partitioned_core.run import evaluate, loss, samples
from experiments.writer_bank.run import extra_panels


@torch.no_grad()
def routing_panel(model, seed):
    record = samples(seed, 1, 1024)[0]
    pairs = (record[0][:, :-1].unfold(1, 2, 1), record[1][0], record[2][0])
    probs = torch.stack([model.route(p) for p in pairs])
    return probs


@torch.no_grad()
def routing_metrics(model, seed):
    # Expert identities are exchangeable. Fit the label permutation on a
    # separate calibration panel, then evaluate it on fresh episodes.
    model.gate_mode = "soft"
    calibration = routing_panel(model, seed + 100000)
    assignment = max(itertools.permutations(range(3)),
                     key=lambda perm: sum(float(calibration[t, :, perm[t]].mean())
                                          for t in range(3)))
    test = routing_panel(model, seed + 200000)
    predictions = test.argmax(-1)
    return {
        "assignment": assignment,
        "mean_probabilities": test.mean(1).tolist(),
        "aligned_accuracy": [float((predictions[t] == assignment[t]).float().mean())
                             for t in range(3)],
        "entropy_nats": float(-(test * test.clamp_min(1e-12).log()).sum(-1).mean()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-start", type=int, default=20)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--width", type=int, default=24)
    parser.add_argument("--output", default="experiments/auto_writer/results.json")
    parser.add_argument("--weights-dir")
    args = parser.parse_args()
    if min(args.seeds, args.steps, args.batch, args.width) < 1:
        parser.error("positive settings required")
    torch.set_num_threads(1)
    start = perf_counter()
    rows = []
    for seed in range(args.seed_start, args.seed_start + args.seeds):
        records = samples(seed, args.steps, args.batch)
        for mode in ("base", "pooled", "oracle", "auto"):
            torch.manual_seed(seed)
            model = AutoWriter(args.width) if mode == "auto" else WriterCore(
                args.width, "task" if mode == "oracle" else mode)
            optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
            for record in records:
                optimizer.zero_grad(set_to_none=True)
                sum(loss(model, task, record[task]) for task in range(3)).backward()
                optimizer.step()
            row = {"seed": seed, "mode": mode, "updates": args.steps,
                   "parameters": sum(p.numel() for p in model.parameters())}
            row.update(evaluate(model, seed))
            row["extra_bpb"] = extra_panels(model, seed)
            if mode == "auto":
                row["routing"] = routing_metrics(model, seed)
                model.gate_mode = "hard"
                row["hard"] = {**evaluate(model, seed), "extra_bpb": extra_panels(model, seed)}
                model.gate_mode = "soft"
                if seed == args.seed_start and args.weights_dir:
                    out = Path(args.weights_dir)
                    out.mkdir(parents=True, exist_ok=True)
                    weights = {k: v.tolist() for k, v in model.state_dict().items()}
                    (out / "auto.json").write_text(json.dumps(weights, separators=(",", ":")) + "\n")
            rows.append(row)
            print(json.dumps(row, allow_nan=False), flush=True)
    paths = ("src/agi_ai/auto_writer.py", "src/agi_ai/writer_core.py", "src/agi_ai/core.py", "src/agi_ai/state.py",
             "src/agi_ai/capacity.py", "src/agi_ai/raw_numeric.py", "src/agi_ai/cognition.py",
             "experiments/partitioned_core/run.py")
    output = {"config": vars(args), "torch": torch.__version__, "rows": rows,
              "source_sha256": {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths},
              "seconds": perf_counter() - start}
    Path(args.output).write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
