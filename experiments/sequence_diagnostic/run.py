"""Frozen checkpoint diagnostics: no updates, same held prompts and labels."""
import hashlib
import itertools
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from agi_ai.sequence_data import SequenceData
from agi_ai.unified_sequence import UnifiedSequence

TASKS = ("language", "semantic", "memory", "correction")


def task_loss(model, batch):
    x, y, mask = batch
    logits = model(x)
    return F.cross_entropy(logits[mask], y[mask])


def gradients(model, held):
    """Held-panel gradient conflict, no optimizer or model updates."""
    named = tuple(model.named_parameters())
    groups = ("embedding", "recurrent", "context", "norm", "decoder", "all")
    vectors = {}
    for task in TASKS:
        g = torch.autograd.grad(task_loss(model, held[task]), tuple(p for _, p in named))
        vectors[task] = {
            grp: torch.cat([v.flatten() for (name, _), v in zip(named, g, strict=True)
                            if grp == "all" or name.startswith(grp + ".")])
            for grp in groups
        }
    norms = {t: {k: float(v.norm()) for k, v in gs.items()} for t, gs in vectors.items()}
    cosines = {}
    for t, u in itertools.combinations(TASKS, 2):
        cosines[f"{t}:{u}"] = {
            grp: float(F.cosine_similarity(vectors[t][grp], vectors[u][grp], dim=0))
            for grp in groups
        }
    return {"norms": norms, "cosines": cosines}


def zero_context(_module, _inputs, output):
    if isinstance(output, tuple):
        return (torch.zeros_like(output[0]), output[1])
    return torch.zeros_like(output)


def zero_query(_module, _inputs, output):
    q, k, v = output.chunk(3, -1)
    return torch.cat((torch.zeros_like(q), k, v), -1)


@torch.no_grad()
def evaluate(model, held):
    rows = {}
    for task, (x, y, mask) in held.items():
        logits = model(x)
        bpb = float(F.cross_entropy(logits[mask], y[mask])) / math.log(2)
        hit = (logits.argmax(-1) == y) & mask
        rows[task] = {"bpb": bpb, "correct_bytes": int(hit.sum()),
                      "target_bytes": int(mask.sum()),
                      "exact": int((hit.sum(1) == mask.sum(1)).sum()), "n": len(x)}
        if task != "language":
            assert (mask.sum(1) == 1).all(), "only one-byte answers evaluated"
    return rows


@torch.no_grad()
def assert_causal(model, held):
    # Perturb suffix after the answer-query point; includes padding, never
    # perturbs prompt or answer labels. For language check a fixed cut point.
    gen = torch.Generator().manual_seed(5521)
    for task, (x, _, mask) in held.items():
        through = (torch.full((len(x),), x.shape[1] // 2) if task == "language"
                   else mask.long().argmax(1))
        changed = torch.where(torch.arange(x.shape[1])[None] <= through[:, None], x,
                              torch.randint(0, 256, x.shape, generator=gen))
        a, b = model(x), model(changed)
        keep = torch.arange(x.shape[1])[None] <= through[:, None]
        torch.testing.assert_close(a[keep], b[keep], atol=1e-5, rtol=1e-5)


def main():
    torch.set_num_threads(1)
    base = Path("experiments/unified_sequence")
    run = json.loads((base / "results.json").read_text())
    initial_seed = run["rows"][0]["seed"]
    data = SequenceData(seed=initial_seed, context=run["context"])
    held = {task: data.batch(task, split="held", batch_size=32,
                            rng=random.Random(80000 + initial_seed + i))
            for i, task in enumerate(TASKS)}
    rows = {}
    for mode in ("gru_joint", "delta_joint", "delta_language"):
        ckpt = base / f"{mode}.npz"
        if not ckpt.exists():
            raise FileNotFoundError(ckpt)
        model = UnifiedSequence(run["width"], memory=mode != "gru_joint")
        with np.load(ckpt) as w:
            model.load_state_dict({k: torch.tensor(w[k]) for k in w.files})
        model.eval()
        assert_causal(model, held)
        intact = evaluate(model, held)
        record = next(r for r in run["rows"] if r["mode"] == mode and r["seed"] == initial_seed)
        for task, row in intact.items():
            assert row["correct_bytes"] == record["held"][task]["correct_bytes"]
            assert abs(row["bpb"] - record["held"][task]["bpb"]) < 1e-5
        g = gradients(model, held)
        handle = model.context.register_forward_hook(zero_context)
        try:
            context_off = evaluate(model, held)
            assert_causal(model, held)
        finally:
            handle.remove()
        queries_off = None
        if model.memory:
            handle = model.context.qkv.register_forward_hook(zero_query)
            try:
                queries_off = evaluate(model, held)
                assert_causal(model, held)
            finally:
                handle.remove()
        assert evaluate(model, held) == intact
        rows[mode] = {"sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest(),
                      "intact": intact, "context_off": context_off,
                      "delta_reads_off": queries_off, "gradients": g}
    output = {"seed": initial_seed, "rows": rows, "task_panel": "same held batches as parent",
              "context": run["context"], "updates": 0, "causality": "all checked"}
    dest = Path(__file__).with_name("results.json")
    dest.write_text(json.dumps(output, indent=2) + "\n")
    for mode, row in rows.items():
        print(mode)
        for t in TASKS:
            variants = [row["intact"][t], row["context_off"][t]]
            if row["delta_reads_off"]:
                variants.append(row["delta_reads_off"][t])
            print(t, [(round(v["bpb"], 4), v["correct_bytes"]) for v in variants])
        print("gradient cosine all", {pair: round(c["all"], 4) for pair, c in row["gradients"]["cosines"].items()})


if __name__ == "__main__":
    main()
