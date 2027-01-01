"""Matched writer routing comparison on Core, pinned current research snapshot."""

import argparse
import copy
import hashlib
import json
import math
import subprocess
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from agi_ai.core import Core, graph, rules

SOURCES = ("state.py", "capacity.py", "raw_numeric.py")
TASKS = ("byte", "graph", "rule")
DATA_HEAD = "ff3e725ad9c1e2cedd546437ec5cd68c48e27c04"


def source_bytes(source):
    return subprocess.check_output(["git", "show", DATA_HEAD + ":src/agi_ai/" + source])


class PartitionCore(Core):
    """All experts run for matched forward compute; explicit task index routes writers."""

    def __init__(self, width, route):
        super().__init__(width)
        self.route = route
        self.task = 0
        self.writers = nn.ModuleList([copy.deepcopy(self.write) for _ in range(2)])
        self.scorers = nn.ModuleList([copy.deepcopy(self.score) for _ in range(2)])

    def encode(self, pairs, additive=False):
        e = F.normalize(self.embedding.weight, dim=-1)
        keys, values = e[pairs].unbind(2)
        gates = [self.score(self.write(keys)).sigmoid()]
        gates += [s(w(keys)).sigmoid() for s, w in zip(self.scorers, self.writers, strict=True)]
        rates = torch.stack(gates)
        if self.route == "partition":
            rates = rates[self.task]
        elif self.route == "shared":
            rates = rates.mean(0)
        else:
            raise ValueError(self.route)
        state = e.new_zeros(len(pairs), e.size(1), e.size(1))
        for k, v, b in zip(keys.unbind(1), values.unbind(1), rates.unbind(1), strict=True):
            k = k.unsqueeze(1)
            residual = v.unsqueeze(1)
            if not additive:
                residual = residual - k.bmm(state)
            state = state + k.transpose(1, 2).bmm(residual * b.unsqueeze(1))
        return state


def sample_windows(source, n):
    data = torch.tensor(list(source_bytes(source)))
    return data.unfold(0, 11, 1)[torch.randint(len(data) - 10, (n,))]


def data(seed, steps, batch):
    torch.manual_seed(seed + 10000)
    rows = []
    for _ in range(steps):
        w = sample_windows("state.py", batch)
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


def loss(model, task, sample):
    model.task = task
    if task == 0:
        return F.cross_entropy(model.language(sample[:, :-1]), sample[:, -1])
    if task == 1:
        edges, node, kind, y, end = sample
        z, h = model.edge(model.encode(edges), node, kind)
        return (F.cross_entropy(z, y) + F.binary_cross_entropy_with_logits(h, end)) / 2
    pairs, q, y = sample
    return F.cross_entropy(model.infer(pairs, q), y)


@torch.no_grad()
def evaluate(model, seed):
    torch.manual_seed(seed + 91000)
    row = {}
    model.task = 0
    for src in SOURCES[1:]:
        w = sample_windows(src, 1024)
        z = model.language(w[:, :-1])
        row[src + "_bpb"] = float(F.cross_entropy(z, w[:, -1]) / math.log(2))
        row[src + "_hits"] = int((z.argmax(1) == w[:, -1]).sum())
    model.task = 2
    p, q, y = rules(1024)
    row["rule"] = int((model.infer(p, q).argmax(1) == y).sum())
    model.task = 1
    for length in (3, 6, 12):
        edges, nodes, k = graph(512, length)
        s = model.encode(edges)
        x = nodes[:, 0]
        stopped = torch.full_like(x, -1)
        for i in range(16):
            z, h = model.edge(s, x, k)
            stopped = torch.where((stopped < 0) & (h > 0), i, stopped)
            x = torch.where(stopped < 0, z.argmax(1), x)
        row["graph" + str(length)] = int(((x == nodes[:, -1]) & (stopped == length)).sum())
    return row


def params(model):
    n = sum(p.numel() for p in model.parameters())
    group = sum(
        p.numel() for k, p in model.named_parameters() if k.startswith(("write.", "score."))
    )
    additional = sum(
        p.numel() for k, p in model.named_parameters() if k.startswith(("writers.", "scorers."))
    )
    shared = sum(p.numel() for p in model.embedding.parameters())
    writer_total = group + additional
    if not isinstance(model, PartitionCore) or model.route == "shared":
        shared += writer_total
    return {
        "params": n,
        "writer_group": group,
        "writer_total": writer_total,
        "shared": shared,
        "state_bytes": 4 * model.embedding.embedding_dim**2,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--width", type=int, default=24)
    ap.add_argument("--seeds", type=int, nargs="+", default=[13, 29, 47])
    ap.add_argument("--weights-dir", default=None)
    args = ap.parse_args()
    torch.set_num_threads(1)
    rows = []
    modes = ["base_joint", "shared_joint", "partition_joint"]
    modes += [f"{task}_{budget}" for task in TASKS for budget in ("same", "total")]
    for seed in args.seeds:
        batches = data(seed, args.steps * 3, args.batch)
        for mode in modes:
            torch.manual_seed(seed)
            single = mode.split("_")[0] in TASKS
            model = (
                Core(args.width)
                if mode == "base_joint"
                else PartitionCore(args.width, "shared" if mode == "shared_joint" else "partition")
            )
            optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
            steps = args.steps * (3 if mode.endswith("_total") else 1)
            tasks = (TASKS.index(mode.split("_")[0]),) if single else (0, 1, 2)
            start = perf_counter()
            for batch in batches[:steps]:
                optimizer.zero_grad()
                sum(loss(model, t, batch[t]) for t in tasks).div(len(tasks)).backward()
                optimizer.step()
            row = dict(
                seed=seed,
                mode=mode,
                updates=steps,
                examples=[steps * args.batch if t in tasks else 0 for t in range(3)],
                seconds=perf_counter() - start,
                **params(model),
                **evaluate(model, seed),
            )
            rows.append(row)
            if seed == args.seeds[0] and args.weights_dir and not single:
                from pathlib import Path

                import numpy as np

                out = Path(args.weights_dir)
                out.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    out / (mode + ".npz"),
                    **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()},
                )
            print(json.dumps(row), flush=True)
    report = {
        "config": vars(args),
        "torch": torch.__version__,
        "data_sha256": {s: hashlib.sha256(source_bytes(s)).hexdigest() for s in SOURCES},
        "rows": rows,
    }
    print("RESULT " + json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
