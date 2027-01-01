"""Paired intervention of writer gain, preserving frozen embeddings and bank allocation."""

import argparse
import json
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from agi_ai.capacity import fit, hard_lookup, sample
from agi_ai.state import RelationState, advance


def geometric_route(e, banks):
    gram = (e @ e.T).square()
    assignment = e.new_zeros(len(e), banks)
    for i in range(len(e)):
        cost = gram[i] @ assignment
        cost[assignment.sum(0) >= len(e) // banks] = torch.inf
        assignment[i, cost.argmin()] = 1
    return assignment.argmax(1)


def overlap_gain(e, routes):
    # Minimizes the surrogate (1-beta)^2 + c*beta^2, holding equal old-key costs.
    # All potential bank keys count, including inactive keys; no target data.
    mask = (routes[:, None] == routes[None, :]) & ~torch.eye(len(e), dtype=torch.bool)
    c = ((e @ e.T).square() * mask).sum(1)
    return (1 + c).reciprocal()


@torch.no_grad()
def encode(e, pairs, banks, routes, rate):
    b = torch.arange(len(pairs))
    s = e.new_zeros(len(pairs), banks, e.size(1), e.size(1))
    for key, val in zip(pairs[:, :, 0].T, pairs[:, :, 1].T, strict=True):
        slot = routes[key]
        cur = s[b, slot]
        k = e[key, None]
        residual = e[val, None] - k.bmm(cur)
        s[b, slot] = cur + k.transpose(1, 2).bmm(residual * rate[key, None, None])
    return s


def world(n, active, panel, seed):
    torch.manual_seed(seed)
    pairs, q, t = sample(n, active, active, True)
    recent = q
    if panel == "gap":
        b = torch.arange(n)
        keys = pairs[:, active:, 0]
        tail = []
        for _ in range(512):
            j = torch.randint(active, (n,))
            k = keys[b, j]
            k = torch.where(k == q, keys[b, (j + 1) % active], k)
            v = keys[b, torch.randint(active, (n,))]
            tail.append(torch.stack([k, v], 1))
            t[b, k] = v
        pairs = torch.cat([pairs, torch.stack(tail, 1)], 1)
        recent = tail[-1][:, 0]
    reconstructed = torch.zeros_like(t)
    for key, val in zip(pairs[:, :, 0].T, pairs[:, :, 1].T, strict=True):
        reconstructed.scatter_(1, key[:, None], val[:, None])
    assert torch.equal(t, reconstructed)
    return pairs, q, recent, t


@torch.no_grad()
def probe(model, s, q, t, routes):
    route_batch = routes.expand(len(q), -1)
    guess = q.clone()
    y = q.clone()
    out = {}
    for depth in range(1, 33):
        guess = hard_lookup(model, s, guess, 1, route_batch)
        y = advance(t, y)
        if depth in (1, 8, 32):
            out[str(depth)] = int((guess == y).sum())
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--n", type=int, default=32)
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = []
    for seed in range(args.seeds):
        torch.manual_seed(seed)
        frozen = RelationState(32, 256)
        trained, _ = fit(32, seed, SimpleNamespace(device="cpu", steps=160))
        worlds = {
            (a, p): world(args.n, a, p, 75000 + seed * 1000 + i)
            for i, (a, p) in enumerate(((64, "cycle"), (256, "cycle"), (256, "gap")))
        }
        for ename, model in (("random", frozen), ("trained", trained)):
            with torch.no_grad():
                e = F.normalize(model.embedding.weight, dim=-1)
                writer = trained.score(trained.write(e)).sigmoid().flatten()
                for rname, route in (
                    ("fixed", torch.arange(256) % 16),
                    ("geometry", geometric_route(e, 16)),
                ):
                    rates = {str(x): torch.full((256,), x) for x in (0.25, 0.5, 0.75, 1.0)}
                    rates["learned"] = writer
                    rates["overlap"] = overlap_gain(e, route)
                    for (active, panel), (pairs, q, recent, t) in worlds.items():
                        for mode, rate in rates.items():
                            s = encode(e, pairs, 16, route, rate)
                            result = probe(model, s, q, t, route)
                            if panel == "gap":
                                result.update(
                                    {
                                        "recent_" + k: v
                                        for k, v in probe(model, s, recent, t, route).items()
                                    }
                                )
                            row = {
                                "seed": seed,
                                "embedding": ename,
                                "routing": rname,
                                "active": active,
                                "panel": panel,
                                "mode": mode,
                                "n": args.n,
                                "rate": float(rate.mean()),
                                "scores": result,
                                "matrix_bytes": 16 * 32 * 32 * 4,
                                "route_bytes": 256 if rname == "geometry" else 0,
                                "direct_table_bytes": 256,
                                "direct_hits": args.n,
                            }
                            rows.append(row)
        print("SEED", seed, flush=True)
    print(
        "RESULT " + json.dumps({"torch": torch.__version__, "rows": rows}, allow_nan=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
