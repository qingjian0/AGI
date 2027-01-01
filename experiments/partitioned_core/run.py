"""Compare shared and task-routed fixed subspace delta memory on Core."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from agi_ai.core import Core, graph, rules


class RoutedCore(Core):
    def __init__(self, width, partitioned=False):
        if width % 2:
            raise ValueError("width must be even")
        super().__init__(width)
        self.partitioned = partitioned
        self.task = 0
        self.width = width

    def vectors(self):
        e = self.embedding.weight
        if self.partitioned:
            # Task-conditioned coordinate selections may overlap in parameter space.
            # Each task uses its own half-width state matrix.
            indices = [(self.task + i) % 4 for i in range(self.width // 2)]
            indices = torch.tensor(indices, device=e.device)
            indices = indices * (self.width // 4) + torch.arange(
                self.width // 2, device=e.device) // 2
            e = e[:, indices]
        return F.normalize(e, dim=-1)

    def encode(self, pairs, additive=False, **kwargs):
        if not self.partitioned:
            return super().encode(pairs, additive, **kwargs)
        if kwargs:
            raise ValueError("carry and masks are outside this experiment")
        e = self.vectors()
        keys, values = F.embedding(pairs, e).unbind(2)
        # Writer remains shared and receives the original full key embedding.
        full_keys = F.embedding(pairs[..., 0], F.normalize(self.embedding.weight, dim=-1))
        rates = self.score(self.write(full_keys)).sigmoid()
        state = e.new_zeros(len(pairs), e.size(1), e.size(1))
        for k, v, b in zip(keys.unbind(1), values.unbind(1), rates.unbind(1), strict=True):
            k = k.unsqueeze(1)
            residual = v.unsqueeze(1)
            if not additive:
                residual = residual - k.bmm(state)
            state = state + k.transpose(1, 2).bmm(residual * b.unsqueeze(1))
        return state

    def lookup(self, state, q, hops):
        if not self.partitioned:
            return super().lookup(state, q, hops)
        if hops < 1:
            raise ValueError("positive depth required")
        e = self.vectors()
        h = F.embedding(q, e).unsqueeze(1)
        for _ in range(hops):
            logits = 12 * h.bmm(state).squeeze(1) @ e.T
            h = (logits.softmax(-1) @ e).unsqueeze(1)
        return logits

    def infer(self, pairs, q):
        if not self.partitioned:
            return super().infer(pairs, q)
        state = self.encode(pairs)
        e = self.vectors()
        reads = e[64:72] @ state @ (e[1] - e[0])
        return self.rule(torch.cat([reads, F.one_hot(q, 8).float()], 1))


def samples(seed, count, batch):
    torch.manual_seed(seed + 10000)
    raw = torch.tensor(list(Path("src/agi_ai/state.py").read_bytes()))
    out = []
    for _ in range(count):
        w = raw.unfold(0, 11, 1)[torch.randint(len(raw) - 10, (batch,))]
        edges, nodes, kind = graph(batch, 3)
        pos = torch.randint(4, (batch,))
        b = torch.arange(batch)
        out.append((w, (edges, nodes[b, pos], kind, nodes[b, (pos + 1).clamp_max(3)],
                        (pos == 3).float()), rules(batch)))
    return out


def loss(m, task, sample):
    m.task = task
    if task == 0:
        return F.cross_entropy(m.language(sample[:, :-1]), sample[:, -1])
    if task == 1:
        edges, node, kind, y, end = sample
        z, h = m.edge(m.encode(edges), node, kind)
        return (F.cross_entropy(z, y) + F.binary_cross_entropy_with_logits(h, end)) / 2
    pairs, q, y = sample
    return F.cross_entropy(m.infer(pairs, q), y)


@torch.no_grad()
def evaluate(m, seed):
    torch.manual_seed(seed + 91000)
    m.task = 0
    raw = torch.tensor(list(Path("src/agi_ai/capacity.py").read_bytes()))
    w = raw.unfold(0, 11, 1)[torch.randint(len(raw) - 10, (1024,))]
    bpb = float(F.cross_entropy(m.language(w[:, :-1]), w[:, -1]) / math.log(2))
    m.task = 2
    pairs, q, y = rules(1024)
    rule = int((m.infer(pairs, q).argmax(1) == y).sum())
    m.task = 1
    counts = {}
    for depth in (3, 6, 12):
        edges, nodes, kind = graph(512, depth)
        s = m.encode(edges)
        x = nodes[:, 0]
        stopped = torch.full_like(x, -1)
        for i in range(16):
            z, h = m.edge(s, x, kind)
            stopped = torch.where((stopped < 0) & (h > 0), i, stopped)
            x = torch.where(stopped < 0, z.argmax(1), x)
        counts[str(depth)] = int(((x == nodes[:, -1]) & (stopped == depth)).sum())
    return {"bpb": bpb, "rule_correct": rule, "graph_correct": counts}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--width", type=int, default=24)
    parser.add_argument("--weights-dir", default=None)
    parser.add_argument("--output", default="experiments/partitioned_core/results.json")
    args = parser.parse_args()
    if args.width % 4:
        parser.error("width must be divisible by four")
    torch.set_num_threads(1)
    rows = []
    start = perf_counter()
    for seed in range(args.seeds):
        records = samples(seed, args.steps, args.batch)
        for partitioned in (False, True):
            for tasks in ((0,), (1,), (2,), (0, 1, 2)):
                torch.manual_seed(seed)
                m = RoutedCore(args.width, partitioned)
                opt = torch.optim.Adam(m.parameters(), lr=0.01)
                for record in records:
                    opt.zero_grad(set_to_none=True)
                    objective = sum(loss(m, t, record[t]) for t in tasks)
                    objective.backward()
                    opt.step()
                row = dict(seed=seed, partitioned=partitioned, tasks=tasks,
                           parameters=sum(p.numel() for p in m.parameters()),
                           updates=args.steps, examples_per_task=args.steps * args.batch,
                           **evaluate(m, seed))
                if seed == 0 and len(tasks) == 3 and args.weights_dir:
                    directory = Path(args.weights_dir)
                    directory.mkdir(parents=True, exist_ok=True)
                    name = "routed" if partitioned else "shared"
                    weights = {k: v.tolist() for k, v in m.state_dict().items()}
                    (directory / (name + ".json")).write_text(
                        json.dumps(weights, separators=(",", ":")) + "\n"
                    )
                rows.append(row)
                print(json.dumps(row), flush=True)
    Path(args.output).write_text(json.dumps({"config": vars(args), "torch": torch.__version__,
        "shared_state_scalars": args.width ** 2,
        "routed_active_state_scalars": (args.width // 2) ** 2,
        "routed_four_state_capacity": 4 * (args.width // 2) ** 2,
        "source_sha256": {name: hashlib.sha256(Path("src/agi_ai", name).read_bytes()).hexdigest()
                          for name in ("state.py", "capacity.py")},
        "seconds": perf_counter() - start, "rows": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
