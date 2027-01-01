"""Matched schedule experiment: one Core, old replay versus novel relation learning."""

import argparse
import copy
import hashlib
import json
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from agi_ai.core import Core, evaluate, graph, rules
from agi_ai.core_relation import relation_loss
from agi_ai.core_retention import exposure, replay_schedule


def old_batch(batch):
    from agi_ai.core import windows

    w = windows("state.py", batch)
    edges, nodes, kind = graph(batch, 3)
    pos = torch.randint(4, (batch,))
    b = torch.arange(batch)
    return {
        "byte": (w,),
        "graph": (edges, nodes[b, pos], kind, nodes[b, (pos + 1).clamp_max(3)], (pos == 3).float()),
        "rule": rules(batch),
    }


def old_loss(model, task, record):
    if task == "byte":
        (w,) = record
        return F.cross_entropy(model.language(w[:, :-1]), w[:, -1])
    if task == "graph":
        e, node, k, y, end = record
        z, halt = model.edge(model.encode(e), node, k)
        return F.cross_entropy(z, y) + F.binary_cross_entropy_with_logits(halt, end)
    pairs, q, y = record
    return F.cross_entropy(model.infer(pairs, q), y)


def episodes(g, n, start, depth):
    ids = torch.rand(n, 128, generator=g).argsort(1)[:, :8] + start
    after = ids.roll(-1, dims=1)
    pos = torch.randint(8, (n,), generator=g)
    order = torch.rand(n, 8, generator=g).argsort(1)
    return (
        torch.stack((ids.gather(1, order), after.gather(1, order)), 2),
        ids[torch.arange(n), pos],
        ids[torch.arange(n), (pos + depth) % 8],
    )


@torch.no_grad()
def metrics(m, seed):
    out = evaluate(m, seed)
    from agi_ai.core import windows

    w = windows("raw_numeric.py", 1024)
    z = m.language(w[:, :-1])
    out["extra_bpb"] = float(F.cross_entropy(z, w[:, -1]) / np.log(2))
    for depth in (2, 4, 6):
        p, q, y = episodes(torch.Generator().manual_seed(72000 + seed + depth), 512, 128, depth)
        out[f"target_{depth}"] = int((m.lookup(m.encode(p), q, depth).argmax(1) == y).sum())
    return out


def update(opt, loss):
    opt.zero_grad()
    loss.backward()
    opt.step()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[13, 29, 47])
    args = ap.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in args.seeds:
        torch.manual_seed(seed)
        base = Core(24)
        opt = torch.optim.Adam(base.parameters(), lr=0.01)
        ledger = [old_batch(32) for _ in range(60)]
        for record in ledger:
            update(opt, sum(old_loss(base, task, record[task]) for task in record))
        before = metrics(base, seed)
        # Reuse old examples, no new labels for replay.
        old = {k: [r[k] for r in ledger[::5]] for k in ledger[0]}
        storage = sum(
            x.numel() * x.element_size() for stream in old.values() for rec in stream for x in rec
        )
        g = torch.Generator().manual_seed(seed + 9821)
        target = [episodes(g, 32, 128, 2) for _ in range(120)]
        for arm, t, r, mode in (
            ("target84", 84, 0, "before"),
            ("target120", 120, 0, "before"),
            ("before", 84, 36, "before"),
            ("after", 84, 36, "after"),
            ("interleaved", 84, 36, "interleaved"),
        ):
            m = copy.deepcopy(base)
            opt2 = torch.optim.Adam(m.parameters(), lr=0.01)
            schedule = replay_schedule(t, r, mode)
            start = perf_counter()
            for task, i in schedule:
                loss = (
                    relation_loss(m, *target[i], 2)
                    if task == "target"
                    else old_loss(m, task, old[task][i])
                )
                update(opt2, loss)
            elapsed = perf_counter() - start
            row = {
                "seed": seed,
                "arm": arm,
                "before": before,
                "after": metrics(m, seed),
                "batches": exposure(schedule),
                "updates": len(schedule),
                "seconds": elapsed,
                "replay_bytes": storage if r else 0,
                "params": sum(p.numel() for p in m.parameters()),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
            if seed == args.seeds[0] and arm in ("interleaved", "target120"):
                path = args.output / (arm + ".npz")
                np.savez_compressed(
                    path, **{k: v.detach().numpy() for k, v in m.state_dict().items()}
                )
                loaded = Core(24)
                with np.load(path) as weights:
                    loaded.load_state_dict({k: torch.from_numpy(weights[k]) for k in weights.files})
                assert metrics(loaded, seed) == row["after"]
    result = {
        "head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "torch": torch.__version__,
        "seeds": args.seeds,
        "warm_updates_per_seed": 60,
        "batch": 32,
        "source_sha256": {
            p: hashlib.sha256(Path("src/agi_ai", p).read_bytes()).hexdigest()
            for p in ("core.py", "state.py", "capacity.py", "raw_numeric.py")
        },
        "rows": rows,
    }
    (args.output / "results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
