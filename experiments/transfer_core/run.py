"""Paired task-exposure study on the existing Core; CPU, no external data."""

import argparse
import json
import math
import subprocess
from time import perf_counter

import torch
from torch.nn import functional as F

from agi_ai import core
from agi_ai.core import Core, evaluate, graph, rules

DATA_HEAD = "9e62542acad41233694bab2e78849e8f4924d5f6"


def windows(source, n):
    data = torch.tensor(
        list(subprocess.check_output(["git", "show", DATA_HEAD + ":src/agi_ai/" + source]))
    )
    return data.unfold(0, 11, 1)[torch.randint(len(data) - 10, (n,))]


def data(seed, steps, batch):
    torch.manual_seed(seed + 10000)
    rows = []
    source = torch.tensor(
        list(subprocess.check_output(["git", "show", DATA_HEAD + ":src/agi_ai/state.py"]))
    )
    for _ in range(steps):
        w = source.unfold(0, 11, 1)[torch.randint(len(source) - 10, (batch,))]
        edges, nodes, kind = graph(batch, 3)
        pos = torch.randint(4, (batch,))
        b = torch.arange(batch)
        pairs, q, y = rules(batch)
        rows.append(
            (
                w,
                (edges, nodes[b, pos], kind, nodes[b, (pos + 1).clamp_max(3)], (pos == 3).float()),
                (pairs, q, y),
            )
        )
    return rows


def loss(m, task, sample):
    if task == 0:
        return F.cross_entropy(m.language(sample[:, :-1]), sample[:, -1])
    if task == 1:
        edges, node, kind, y, end = sample
        z, h = m.edge(m.encode(edges), node, kind)
        return (F.cross_entropy(z, y) + F.binary_cross_entropy_with_logits(h, end)) / 2
    pairs, q, y = sample
    return F.cross_entropy(m.infer(pairs, q), y)


def projected(grads, eps=1e-12):
    """Symmetric pairwise projections on the shared vector, fixed task order."""
    rows = []
    for i, g in enumerate(grads):
        row = g.clone()
        for j, other in enumerate(grads):
            if i != j:
                dot = (row * other).sum()
                row = row - dot.clamp_max(0) / other.square().sum().clamp_min(eps) * other
        rows.append(row)
    return torch.stack(rows).mean(0)


def shared_gradient_update(m, losses, project):
    params = list(m.parameters())
    shared_ids = {
        id(p)
        for name, p in m.named_parameters()
        if name.startswith(("embedding.", "write.", "score."))
    }
    grads = [torch.autograd.grad(item, params, allow_unused=True) for item in losses]
    mask = [i for i, p in enumerate(params) if id(p) in shared_ids]
    flat = [
        torch.cat(
            [((g[i] if g[i] is not None else torch.zeros_like(params[i])).flatten()) for i in mask]
        )
        for g in grads
    ]
    cos = [float(F.cosine_similarity(flat[i], flat[j], dim=0)) for i, j in ((0, 1), (0, 2), (1, 2))]
    for i, p in enumerate(params):
        present = [g[i] for g in grads if g[i] is not None]
        p.grad = sum(present) / len(losses) if present else None
    if project:
        v = projected(flat)
        offset = 0
        for i in mask:
            size = params[i].numel()
            params[i].grad = v[offset : offset + size].reshape_as(params[i]).clone()
            offset += size
    return cos


@torch.no_grad()
def eval_extra(m, seed):
    torch.manual_seed(seed + 231000)
    w = windows("raw_numeric.py", 1024)
    pred = m.language(w[:, :-1])
    return {
        "extra_byte": int((pred.argmax(1) == w[:, -1]).sum()),
        "extra_bpb": float(F.cross_entropy(pred, w[:, -1]) / math.log(2)),
    }


def main():
    core.windows = windows
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--width", type=int, default=24)
    parser.add_argument("--weights-dir", default=None)
    args = parser.parse_args()
    torch.set_num_threads(1)
    results = []
    modes = (
        "byte_same",
        "graph_same",
        "rule_same",
        "byte_total",
        "graph_total",
        "rule_total",
        "joint",
        "projected",
        "alternating",
    )
    for seed in range(args.seeds):
        records = data(seed, args.steps * 3, args.batch)
        for mode in modes:
            torch.manual_seed(seed)
            m = Core(args.width)
            opt = torch.optim.Adam(m.parameters(), lr=0.01)
            exposure = [0, 0, 0]
            pair_cos = []
            updates = 0
            start = perf_counter()
            single = mode.split("_")[0] in ("byte", "graph", "rule")
            task = ("byte", "graph", "rule").index(mode.split("_")[0]) if single else -1
            n = args.steps * (3 if mode.endswith("_total") else 1)
            for record in records[:n]:
                batches = (
                    [(task,)]
                    if single
                    else ([(0,), (1,), (2,)] if mode == "alternating" else [(0, 1, 2)])
                )
                for tasks in batches:
                    opt.zero_grad(set_to_none=True)
                    losses = [loss(m, k, record[k]) for k in tasks]
                    if len(tasks) == 3:
                        pair_cos.append(shared_gradient_update(m, losses, mode == "projected"))
                    else:
                        losses[0].backward()
                    opt.step()
                    updates += 1
                    for k in tasks:
                        exposure[k] += args.batch
            seconds = perf_counter() - start
            row = dict(
                seed=seed,
                mode=mode,
                exposures=exposure,
                updates=updates,
                seconds=seconds,
                params=sum(p.numel() for p in m.parameters()),
                **evaluate(m, seed),
                **eval_extra(m, seed),
            )
            if pair_cos:
                cos = torch.tensor(pair_cos)
                row["gradient_mean_cosine"] = cos.mean(0).tolist()
                row["gradient_negative_fraction"] = (cos < 0).float().mean(0).tolist()
            if (
                seed == 0
                and args.weights_dir
                and mode in ("byte_same", "joint", "projected", "alternating")
            ):
                from pathlib import Path

                out = Path(args.weights_dir)
                out.mkdir(parents=True, exist_ok=True)
                (out / (mode + ".json")).write_text(
                    json.dumps({k: v.tolist() for k, v in m.state_dict().items()})
                )
            results.append(row)
            print(json.dumps(row, allow_nan=False), flush=True)
    print(
        "RESULT "
        + json.dumps(
            {
                "config": vars(args),
                "torch": torch.__version__,
                "rows": results,
                "source_head": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], text=True
                ).strip(),
            },
            allow_nan=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
