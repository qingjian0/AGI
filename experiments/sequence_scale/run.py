"""Paired continuation of the two joint seed-151 byte checkpoints."""
import hashlib
import json
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from agi_ai.sequence_data import SequenceData
from agi_ai.unified_sequence import UnifiedSequence

# Import the unchanged parent evaluation (same held prompts and exact generation).
from experiments.unified_sequence.run import TASKS, evaluate


def main():
    torch.set_num_threads(1)
    base = Path("experiments/unified_sequence")
    result = json.loads((base / "results.json").read_text())
    seed = result["rows"][0]["seed"]
    width, context, batch_size = (result[k] for k in ("width", "context", "batch_per_task"))
    data = SequenceData(seed=seed, context=context)
    held = {task: data.batch(task, "held", 32, random.Random(80000 + seed + i))
            for i, task in enumerate(TASKS)}
    r = {t: random.Random(75540 + seed + i) for i, t in enumerate(TASKS)}
    records = []
    counts = dict.fromkeys(TASKS, 0)
    for _ in range(300):
        rows = [data.batch(t, "train", batch_size, r[t]) for t in TASKS]
        for t, row in zip(TASKS, rows, strict=True):
            counts[t] += int(row[2].sum())
        records.append(tuple(torch.cat([a[k] for a in rows]) for k in range(3)))

    report = {"seed": seed, "additional_updates_per_model": 300,
              "batch_per_task": batch_size, "supervised_bytes_per_model": counts,
              "fresh_optimizer": True, "manifest": data.manifest(), "rows": []}
    out = Path(__file__).parent
    for mode in ("gru_joint", "delta_joint"):
        model = UnifiedSequence(width, mode == "delta_joint")
        path = base / f"{mode}.npz"
        with np.load(path) as w:
            model.load_state_dict({k: torch.tensor(w[k]) for k in w.files})
        opt = torch.optim.AdamW(model.parameters(), lr=.003)
        baseline = evaluate(model, held)
        previous = next(v for v in result["rows"] if v["mode"] == mode and v["seed"] == seed)
        assert baseline == previous["held"]
        milestones = [{"additional_updates": 0, "held": baseline}]
        started = perf_counter()
        for i, (x, y, mask) in enumerate(records, 1):
            opt.zero_grad(set_to_none=True)
            z = model(x)
            per_byte = F.cross_entropy(z.flatten(0, 1), y.flatten(), reduction="none").reshape_as(y)
            components = []
            for j in range(len(TASKS)):
                s = slice(j * batch_size, (j + 1) * batch_size)
                components.append(per_byte[s][mask[s]].mean())
            loss = torch.stack(components).mean()
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            if i in (150, 300):
                milestone = {"additional_updates": i, "held": evaluate(model, held)}
                milestones.append(milestone)
                print(mode, json.dumps(milestone), flush=True)
        duration = perf_counter() - started
        dest = out / f"{mode}_450.npz"
        np.savez_compressed(dest, **{k: v.detach().numpy() for k, v in model.state_dict().items()})
        restored = UnifiedSequence(width, mode == "delta_joint")
        with np.load(dest) as w:
            restored.load_state_dict({k: torch.tensor(w[k]) for k in w.files})
        assert evaluate(restored, held) == milestones[-1]["held"]
        row = {"mode": mode, "initial_steps": previous["steps"], "seconds": duration,
               "start_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
               "end_sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
               "milestones": milestones}
        report["rows"].append(row)
        (out / "results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
