"""Compare causal relational prefix memory with GRU and delta state.

All arms start from random initialization, see identical task batches and
have almost identical parameter counts. CPU wall time and inference-state
cost differ; equal optimizer updates do not imply equal FLOPs.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from agi_ai.independent_semantics import evaluate_semantics
from agi_ai.sequence_data import SequenceData
from agi_ai.shared_architecture import SharedRelationalSequence
from agi_ai.unified_sequence import UnifiedSequence
from experiments.unified_sequence.run import TASKS, evaluate, score


def build(mode, width):
    if mode == "relational":
        return SharedRelationalSequence(width)
    return UnifiedSequence(width, memory=mode == "delta")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", default=[241, 251, 257])
    parser.add_argument("--context", type=int, default=128)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True, parents=True)
    result = []
    for seed in args.seeds:
        data = SequenceData(seed, args.context)
        held = {t: data.batch(t, "held", 48, random.Random(80000+seed+i))
                for i, t in enumerate(TASKS)}
        rngs = [random.Random(10000+seed+i) for i in range(len(TASKS))]
        batches = [{t: data.batch(t, "train", args.batch, rngs[i])
                    for i, t in enumerate(TASKS)} for _ in range(args.steps)]
        for mode in ("gru", "delta", "relational"):
            torch.manual_seed(seed)
            model = build(mode, args.width)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
            counts = dict.fromkeys(TASKS, 0)
            start = perf_counter()
            curve = []
            for step, batch in enumerate(batches):
                optimizer.zero_grad(set_to_none=True)
                losses = []
                for task in TASKS:
                    x, y, m = batch[task]
                    length = int(m.nonzero()[:, 1].max()) + 1
                    loss, _ = score(model, (x[:, :length], y[:, :length], m[:, :length]))
                    losses.append(loss)
                    counts[task] += int(m.sum())
                loss = torch.stack(losses).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                if (step+1)%25 == 0 or step+1 == args.steps:
                    curve.append({"step": step+1, "loss": float(loss.detach())})
            elapsed = perf_counter() - start
            row = {"seed": seed, "mode": mode, "steps": args.steps,
                   "parameters": sum(p.numel() for p in model.parameters()),
                   "target_bytes": counts, "train_seconds": elapsed,
                   "curve": curve, "held": evaluate(model, held)}
            # Independent source-and-call evaluation is actual free generation,
            # not selecting among provided output candidates.
            independent = evaluate_semantics(model, seed=49007+seed, pairs=4, batch=8)
            row["independent"] = independent
            if seed == args.seeds[0]:
                path = args.out / f"{mode}.npz"
                np.savez_compressed(path, **{k: v.detach().numpy()
                                            for k, v in model.state_dict().items()})
                loaded = build(mode, args.width)
                with np.load(path) as weights:
                    loaded.load_state_dict({k: torch.tensor(weights[k]) for k in weights.files})
                assert evaluate(loaded, held) == row["held"]
                row["weight_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            result.append(row)
            print(json.dumps({k:v for k,v in row.items() if k!="independent"}), flush=True)
            report = {"rows": result, "manifest": data.manifest(),
                      "context": args.context, "batch_per_task": args.batch,
                      "width": args.width, "torch": torch.__version__, "threads": 1,
                      "state_cost": "K/V retained prefix would require O(T*d) values vs fixed-width GRU O(d) or delta O(d^2); actual peak memory not measured",
                      "scope": "equal supervised bytes and updates; generated task calls not general semantics, independent held complete outputs assessed"}
            (args.out/"results.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
