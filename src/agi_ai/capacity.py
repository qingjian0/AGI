"""Paired capacity and routing probes for RelationState."""

import json
from time import perf_counter

import torch
from torch.nn import functional as F

from agi_ai.state import RelationState, advance, episode


def sample(n, active, extra, cycle=False):
    pairs, q, table = episode(n, active, extra, cycle)
    ids = torch.rand(n, 256).argsort(1)[:, :active]
    batch = torch.arange(n)
    return (
        ids[batch[:, None, None], pairs],
        ids[batch, q],
        torch.zeros(n, 256, dtype=torch.long).scatter_(1, ids, ids.gather(1, table)),
    )


def fit(width, seed, args):
    torch.manual_seed(seed)
    model = RelationState(width, 256).to(args.device)
    opt = torch.optim.Adam(model.parameters(), lr=0.02)
    torch.manual_seed(3000 + seed)
    start = perf_counter()
    for _ in range(args.steps):
        pairs, q, t = [x.to(args.device) for x in sample(64, 12, 8)]
        state = model.encode(pairs)
        y = advance(t, q)
        loss = F.cross_entropy(model.lookup(state, q, 1), y) + F.cross_entropy(
            model.lookup(state, q, 2), advance(t, y)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.cpu(), perf_counter() - start


@torch.no_grad()
def balanced_routes(pairs, banks):
    """Assign unique keys in first-observed order, reserving no slot for unseen keys."""
    if not 1 <= banks <= 256:
        raise ValueError("invalid bank count")
    keys = pairs[:, :, 0]
    first = keys.new_full((len(keys), 256), keys.size(1))
    first.scatter_reduce_(
        1, keys, torch.arange(keys.size(1), device=keys.device).expand_as(keys), "amin"
    )
    return (first.argsort(1).argsort(1) % banks).byte()


@torch.no_grad()
def bank_encode(model, pairs, banks, routes=None):
    e = F.normalize(model.embedding.weight, dim=-1)
    keys, values = e[pairs].unbind(2)
    rates = model.score(model.write(keys)).sigmoid()
    n = len(pairs)
    state = e.new_zeros(n, banks, e.size(1), e.size(1))
    batch = torch.arange(n)
    for i in range(pairs.size(1)):
        key = pairs[:, i, 0]
        slot = key % banks if routes is None else routes[batch, key].long()
        current = state[batch, slot]
        k = keys[:, i, None]
        delta = values[:, i, None] - k.bmm(current)
        state[batch, slot] = current + k.transpose(1, 2).bmm(delta * rates[:, i, None])
    return state


def hard_lookup(model, state, q, depth, routes=None):
    batch = torch.arange(len(q))
    for _ in range(depth):
        slot = q % state.size(1) if routes is None else routes[batch, q].long()
        q = model.lookup(state[batch, slot], q, 1).argmax(1)
    return q


@torch.no_grad()
def evaluate(model, seed):
    torch.manual_seed(90000 + seed)
    rows = []
    for active in (12, 16, 32, 64, 128, 256):
        for panel in ("random", "cycle", "gap"):
            pairs, q, t = sample(128, active, active, panel == "cycle")
            if panel == "gap":
                # Additional writes avoid the queried key, updating other edges.
                batch = torch.arange(len(q))
                for _ in range(128):
                    j = torch.randint(active, (len(q),))
                    k = pairs[batch, active + j, 0]
                    k = torch.where(k == q, pairs[batch, active + (j + 1) % active, 0], k)
                    v = pairs[batch, active + torch.randint(active, (len(q),)), 0]
                    t[batch, k] = v
                    pairs = torch.cat([pairs, torch.stack([k, v], 1)[:, None]], 1)
            truth = q
            targets = {}
            for d in range(1, 33):
                truth = advance(t, truth)
                if d in (1, 2, 8, 32):
                    targets[d] = truth
            for banks in (1, 4, 16):
                state = (
                    model.encode(pairs)[:, None] if banks == 1 else bank_encode(model, pairs, banks)
                )
                row = {
                    "active": active,
                    "panel": panel,
                    "banks": banks,
                    "state_bytes": state[0].numel() * state.element_size(),
                }
                row["hard"] = [
                    int((hard_lookup(model, state, q, d) == y).sum()) for d, y in targets.items()
                ]
                if banks == 1:
                    row["soft"] = [
                        int((model.lookup(state[:, 0], q, d).argmax(1) == y).sum())
                        for d, y in targets.items()
                    ]
                rows.append(row)
    return rows


def benchmark(args):
    torch.set_num_threads(1)
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    runs = []
    for seed in range(args.seeds):
        for width in (args.width, args.width * 2):
            model, seconds = fit(width, seed, args)
            if seed == 0:
                path = root / f"weights_{width}.json"
                path.write_text(json.dumps({k: v.tolist() for k, v in model.state_dict().items()}))
                model = RelationState(width, 256)
                model.load_state_dict(
                    {k: torch.tensor(v) for k, v in json.loads(path.read_text()).items()}
                )
            rows = evaluate(model, seed)
            runs.append(
                {
                    "seed": seed,
                    "width": width,
                    "parameters": sum(p.numel() for p in model.parameters()),
                    "fit_seconds": seconds,
                    "scores": rows,
                }
            )
            print(seed, width, seconds, flush=True)
    (root / "results.json").write_text(
        json.dumps(
            {
                "steps": args.steps,
                "n": 128,
                "depths": [1, 2, 8, 32],
                "torch": torch.__version__,
                "runs": runs,
            }
        )
        + "\n"
    )
