"""Matched old replay and probability-preservation continuation of one model."""
import argparse
import hashlib
import json
import platform
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from agi_ai.cognition_retention import prediction_preservation
from agi_ai.independent_semantics import evaluate_binary, evaluate_semantics
from agi_ai.sequence_data import SequenceData
from agi_ai.unified_sequence import UnifiedSequence
from experiments.sequence_continual.run import trim
from experiments.unified_sequence.run import TASKS, evaluate, score

OUT = Path(__file__).parent
BASE = OUT.parent / "unified_sequence/delta_joint.npz"
OLD = ("language", "semantic", "memory")
MODES = ("interleave", "strong_replay", "distill", "reliable_distill")


def independent(model, seed):
    def compact(rows):
        return {family: {k: v for k, v in row.items() if k != "cases"}
                for family, row in rows.items()}
    return {
        "direct": compact(evaluate_semantics(model, seed=seed+42000, pairs=3, batch=6)),
        "binary": evaluate_binary(model, seed=seed+43000, pairs=8, batch=16),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--seeds", type=int, nargs="+", default=[257, 263, 269])
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    with np.load(BASE) as w:
        weights = {k: torch.tensor(w[k]) for k in w.files}
    data = SequenceData(context=128)
    teacher = UnifiedSequence(width=32, memory=True)
    teacher.load_state_dict(weights)
    teacher.eval()
    rows = []
    for seed in args.seeds:
        held = {t: data.batch(t, split="held", batch_size=64,
                              rng=random.Random(seed+41000+i)) for i, t in enumerate(TASKS)}
        rngs = {t: random.Random(seed+40000+i) for i, t in enumerate(TASKS)}
        all_batches = [{t: trim(data.batch(t, batch_size=8 if t == "correction" else 4,
                                         rng=rngs[t])) for t in TASKS}
                       for _ in range(args.steps)]
        start = perf_counter()
        with torch.no_grad():
            frozen = [{t: teacher(batch[t][0]) for t in OLD} for batch in all_batches]
        teacher_seconds = perf_counter() - start
        counts = {t: sum(int(b[t][2].sum()) for b in all_batches) for t in TASKS}
        accepted = {t: sum(int(((f[t].argmax(-1) == b[t][1]) & b[t][2]).sum())
                           for b, f in zip(all_batches, frozen, strict=True)) for t in OLD}
        model = UnifiedSequence(width=32, memory=True)
        model.load_state_dict(weights)
        warm = {"held": evaluate(model, held), "independent": independent(model, seed)}
        for mode in MODES:
            model.load_state_dict(weights)
            opt = torch.optim.AdamW(model.parameters(), lr=.001)
            start = perf_counter()
            curve = []
            for step, (batches, frozen_logits) in enumerate(zip(all_batches, frozen, strict=True)):
                corr, _ = score(model, batches["correction"])
                loss = corr
                for task in OLD:
                    ce, student = score(model, batches[task])
                    if mode in ("distill", "reliable_distill"):
                        x, y, mask = batches[task]
                        del x
                        kl = prediction_preservation(student, frozen_logits[task], y, mask,
                                                     reliable_only=mode == "reliable_distill")
                        # Same strong replay label weight; KL is additional.
                        loss = loss + ce + kl
                    else:
                        loss = loss + (.5 if mode == "interleave" else 1.) * ce
                opt.zero_grad(set_to_none=True)
                assert torch.isfinite(loss)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                opt.step()
                if step == args.steps-1 or (step+1) % 10 == 0:
                    curve.append({"step": step+1, "correction_ce": float(corr.detach()),
                                  "joint_loss": float(loss.detach())})
            elapsed = perf_counter() - start
            final = {"held": evaluate(model, held), "independent": independent(model, seed)}
            row = {"seed": seed, "mode": mode, "warm": warm, "final": final,
                   "supervised_bytes": counts, "teacher_correct_replay_bytes": accepted,
                   "steps": args.steps, "train_seconds": elapsed,
                   "teacher_cache_seconds": teacher_seconds if "distill" in mode else 0.,
                   "curve": curve}
            if seed == args.seeds[0]:
                path = args.out / (mode + ".npz")
                np.savez_compressed(path, **{k: v.detach().numpy() for k, v in model.state_dict().items()})
                restored = UnifiedSequence(width=32, memory=True)
                with np.load(path) as w:
                    restored.load_state_dict({k: torch.tensor(w[k]) for k in w.files})
                assert evaluate(restored, held) == final["held"]
                row["weight_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            rows.append(row)
            (args.out / "results.json").write_text(json.dumps({
                "checkpoint_sha256": hashlib.sha256(BASE.read_bytes()).hexdigest(),
                "initializations": 1, "data_seeds": args.seeds,
                "parameters": sum(p.numel() for p in model.parameters()),
                "actual_adam_updates": sum(r["steps"] for r in rows),
                "manifest": data.manifest(), "torch": torch.__version__,
                "python": platform.python_version(), "device": "CPU", "threads": 1,
                "rows": rows}, indent=2)+"\n")
            print(seed, mode, json.dumps({t: {k: v for k,v in r.items() if k in ("bpb","greedy_exact")}
                                          for t,r in final["held"].items()}), flush=True)


if __name__ == "__main__":
    main()
