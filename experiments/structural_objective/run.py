"""Matched shared-state transition regularization experiment, from scratch."""
import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from agi_ai.independent_semantics import evaluate_binary, evaluate_semantics
from agi_ai.sequence_data import SequenceData
from agi_ai.structural_objective import forward_with_state, observed_prefix, transition_geometry
from agi_ai.unified_sequence import UnifiedSequence
from experiments.unified_sequence.run import TASKS, evaluate


def train(args, data, seed, mode, batches):
    torch.manual_seed(seed)
    model = UnifiedSequence(width=args.width, memory=True)
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    counts = {t: 0 for t in TASKS}
    pairs = {t: [0, 0] for t in TASKS}
    curve = []
    started = perf_counter()
    for step, batch in enumerate(batches):
        opt.zero_grad(set_to_none=True)
        primary, structural = [], []
        for t in TASKS:
            x, y, m = batch[t]
            length = int(m.nonzero()[:, 1].max()) + 1
            x, y, m = x[:, :length], y[:, :length], m[:, :length]
            obs = observed_prefix(m, language=t == "language")
            # All current nonlanguage targets are exactly one byte each.
            assert not (m & ~obs).any()
            logits, h = forward_with_state(model, x, obs)
            loss = F.cross_entropy(logits[m], y[m])
            primary.append(loss)
            counts[t] += int(m.sum())
            if mode != "baseline":
                aux, n = transition_geometry(h, x, obs, corrupt=mode == "shuffled")
                structural.append(aux)
                for hidx, count in enumerate(n):
                    pairs[t][hidx] += count
        loss = torch.stack(primary).mean()
        aux_loss = torch.stack(structural).mean() if structural else loss * 0.0
        total = loss + args.weight * aux_loss
        assert torch.isfinite(total)
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if (step + 1) % 25 == 0 or step + 1 == args.steps:
            curve.append({"step": step + 1, "nll": float(loss.detach()),
                          "structural": float(aux_loss.detach())})
    elapsed = perf_counter() - started
    held = {t: data.batch(t, "held", batch_size=64,
                         rng=random.Random(800000 + seed + i)) for i, t in enumerate(TASKS)}
    # Different source functions from all training, matching inputs by byte multiset.
    independent = evaluate_semantics(model, seed=81901+seed, pairs=8, batch=16)
    binary = evaluate_binary(model, seed=81901+seed, pairs=8, batch=16)
    row = {"seed": seed, "mode": mode, "steps": args.steps,
               "parameters": sum(p.numel() for p in model.parameters()), "supervised_bytes": counts,
               "transition_pairs": pairs, "train_seconds": elapsed, "curve": curve,
               "held": evaluate(model, held), "independent": independent, "independent_binary": binary}
    if seed == args.seeds[0]:
        weight = args.out / f"{mode}.npz"
        np.savez_compressed(weight, **{k: v.detach().numpy() for k, v in model.state_dict().items()})
        other = UnifiedSequence(width=args.width, memory=True)
        with np.load(weight) as w:
            other.load_state_dict({k: torch.tensor(w[k]) for k in w.files})
        assert evaluate(other, held) == row["held"]
        row["weight_sha256"] = hashlib.sha256(weight.read_bytes()).hexdigest()
    # Report independent macros without presenting teacher forcing as exact execution.
    n = sum(d["examples"] for d in independent.values())
    print(json.dumps({"seed": seed, "mode": mode, "code_bpb": row["held"]["language"]["bpb"],
                      "held": {t: row["held"][t]["greedy_exact"] for t in TASKS[1:]},
                      "independent": [sum(d["greedy_exact"] for d in independent.values()), n],
                      "paired_rank": sum(d["paired_rank"] for d in independent.values()),
                      "binary_pair_exact": sum(d["paired_greedy_exact"] for d in binary.values()),
                      "train_seconds": elapsed}), flush=True)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--context", type=int, default=96)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--weight", type=float, default=.2)
    parser.add_argument("--seeds", type=int, nargs="+", default=[251, 257, 263])
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in args.seeds:
        data = SequenceData(seed=seed, context=args.context)
        rngs = [random.Random(300000+seed+i) for i in range(len(TASKS))]
        batches = [{t: data.batch(t, "train", batch_size=args.batch, rng=rngs[i])
                    for i, t in enumerate(TASKS)} for _ in range(args.steps)]
        for mode in ("baseline", "geometry", "shuffled"):
            rows.append(train(args, data, seed, mode, batches))
            result = {"rows": rows, "manifest": data.manifest(), "width": args.width,
                          "auxiliary_weight": args.weight, "context": args.context,
                          "batch_per_task": args.batch, "torch": torch.__version__,
                          "device": "CPU", "threads": 1,
                          "notes": "Equal initialization, samples, steps and parameter count; auxiliary compute differs."}
            (args.out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print("total_optimizer_updates", sum(r["steps"] for r in rows))
    print("mean_held_code_bpb", {m: sum(r["held"]["language"]["bpb"] for r in rows if r["mode"] == m) /
                                 len(args.seeds) for m in ("baseline", "geometry", "shuffled")})
    print("mean_auxiliary_positive_pairs", {m: math.fsum(sum(sum(v) for v in r["transition_pairs"].values())
          for r in rows if r["mode"] == m) / len(args.seeds)
          for m in ("baseline", "geometry", "shuffled")})


if __name__ == "__main__":
    main()
