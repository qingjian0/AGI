"""Shared delta memory across byte streams, typed graphs and partial truth tables."""

import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from agi_ai.doubling_discovery import discover_by_doubling
from agi_ai.mapping_discovery import discover_mapping
from agi_ai.numeric_execution import execute_with_evidence
from agi_ai.state import RelationState


class Core(RelationState):
    def __init__(self, width):
        super().__init__(width, 256)
        self.stop = nn.Linear(1, 1)
        self.decoder = nn.Sequential(nn.Linear(3 * width, 64), nn.GELU(), nn.Linear(64, 256))
        self.rule = nn.Sequential(nn.Linear(16, 64), nn.GELU(), nn.Linear(64, 2))

    def compile_rollout(self, state, kind, *, chunk=32):
        """Opt-in inference-only rollout over frozen hard model decisions."""
        from agi_ai.compiled_rollout import compile_core

        return compile_core(self, state, kind, chunk=chunk)

    def discover_numeric(self, symbols, observe, calibration, *, budget=4096, alpha=0.008,
                         strategy="cycle"):
        """Conditional arithmetic coordinate discovery; doubling is opt-in."""
        strategies = {"cycle": discover_mapping, "doubling": discover_by_doubling}
        if strategy not in strategies:
            raise ValueError("unknown discovery strategy")
        return strategies[strategy](symbols, observe, calibration, budget=budget, alpha=alpha)

    def execute_numeric(self, op, left, right, candidates, queries, observe, calibration,
                        *, budget=4096, alpha=0.008, verification_queries=(), certify_singleton=False):
        """Opt-in evidence-gated numeric execution; leaves neural state unchanged."""
        return execute_with_evidence(
            op, left, right, candidates, queries, observe, calibration,
            budget=budget, alpha=alpha, verification_queries=verification_queries,
            certify_singleton=certify_singleton,
        )

    def edge(self, state, node, kind):
        logits = self.lookup(state, node + 128 * kind, 1)[:, :128]
        halt = self.stop(logits.gather(1, node[:, None])).flatten()
        return logits, halt

    def language(self, x):
        s = self.encode(x.unfold(1, 2, 1))
        return self.lookup(s, x[:, -1], 1) + self.decoder(self.embedding(x[:, -3:]).flatten(1))

    def infer(self, pairs, q):
        state = self.encode(pairs)
        e = F.normalize(self.embedding.weight)
        reads = e[64:72] @ state @ (e[1] - e[0])
        return self.rule(torch.cat([reads, F.one_hot(q, 8).float()], 1))


def graph(n, length):
    # One chain plus a competing edge of the other type at every node.
    nodes = torch.rand(n, 128).argsort(1)[:, : length + 1]
    kinds = torch.randint(2, (n, 1))
    dest = torch.cat([nodes[:, 1:], nodes[:, -1:]], 1)
    edges = torch.cat(
        [
            torch.stack([nodes + 128 * kinds, dest], 2),
            torch.stack([nodes + 128 * (1 - kinds), nodes.roll(1, 1)], 2),
        ],
        1,
    )
    return (
        edges[torch.arange(n)[:, None], torch.rand(edges.shape[:2]).argsort(1)],
        nodes,
        kinds.flatten(),
    )


def rules(n):
    ids = torch.rand(n, 8).argsort(1)
    a = torch.randint(3, (n, 1))
    b = (a + torch.randint(1, 3, (n, 1))) % 3
    x, y = (ids >> a) & 1, (ids >> b) & 1
    labels = torch.where(torch.rand(n, 1) < 0.5, x ^ y, x & y)
    return torch.stack([64 + ids[:, :-1], labels[:, :-1]], 2), ids[:, -1], labels[:, -1]


def windows(source, n):
    data = torch.tensor(list(Path(__file__).with_name(source).read_bytes()))
    return data.unfold(0, 11, 1)[torch.randint(len(data) - 10, (n,))]


def train(seed, steps, width, joint):
    torch.manual_seed(seed)
    m = Core(width)
    opt = torch.optim.Adam(m.parameters(), lr=0.01)
    for step in range(steps):
        data = windows("state.py", 64)
        edges, nodes, k = graph(64, 3)
        pairs, q, y = rules(64)
        loss = F.cross_entropy(m.language(data[:, :-1]), data[:, -1])
        if joint:
            pos = torch.randint(4, (64,))
            batch = torch.arange(64)
            z, h = m.edge(m.encode(edges), nodes[batch, pos], k)
            loss = (
                loss
                + F.cross_entropy(z, nodes[batch, (pos + 1).clamp_max(3)])
                + F.binary_cross_entropy_with_logits(h, (pos == 3).float())
                + F.cross_entropy(m.infer(pairs, q), y)
            )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return m


@torch.no_grad()
def evaluate(m, seed):
    torch.manual_seed(91000 + seed)
    w = windows("capacity.py", 1024)
    z = m.language(w[:, :-1])
    row = {
        "byte": int((z.argmax(1) == w[:, -1]).sum()),
        "bpb": float(F.cross_entropy(z, w[:, -1]) / 0.69314718),
    }
    pairs, q, y = rules(1024)
    row["rule"] = int((m.infer(pairs, q).argmax(1) == y).sum())
    row["zero"] = int((y == 0).sum())
    for length in (3, 6, 12):
        edges, nodes, k = graph(512, length)
        s = m.encode(edges)
        x = nodes[:, 0]
        stopped = torch.full_like(x, -1)
        for i in range(16):
            z, h = m.edge(s, x, k)
            stopped = torch.where((stopped < 0) & (h > 0), i, stopped)
            x = torch.where(stopped < 0, z.argmax(1), x)
        row[str(length)] = int(((x == nodes[:, -1]) & (stopped == length)).sum())
    return row


def benchmark(args):
    if args.device != "cpu":
        raise ValueError("core benchmark uses CPU")
    torch.set_num_threads(1)
    args.output.mkdir(exist_ok=True, parents=True)
    rows = []
    for seed in range(args.seeds):
        for joint in [False, True]:
            m = train(seed, args.steps, args.width, joint)
            rows.append(dict(seed=seed, joint=joint, **evaluate(m, seed)))
            if joint and seed == 0:
                (args.output / "core.json").write_text(
                    json.dumps({k: v.tolist() for k, v in m.state_dict().items()})
                )
    (args.output / "metrics.json").write_text(
        json.dumps({"width": args.width, "steps": args.steps, "rows": rows}, indent=2) + "\n"
    )

