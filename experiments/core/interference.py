"""Paired causal swaps: codebook vs learned write rate, with fixed routing budget."""

import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from agi_ai.capacity import RelationState, bank_encode, fit, hard_lookup, sample
from agi_ai.state import advance


def route(e, banks):
    gram = (F.normalize(e) @ F.normalize(e).T).square()
    assignment = e.new_zeros(len(e), banks)
    for i in range(len(e)):
        cost = gram[i] @ assignment
        cost[assignment.sum(0) >= len(e) // banks] = torch.inf
        assignment[i, cost.argmin()] = 1
    return assignment.argmax(1)


def regularize(model):
    # Label-free post-training repair of within-bank interference.
    w = model.embedding.weight
    opt = torch.optim.Adam([w], lr=0.03)
    for step in range(40):
        if step % 10 == 0:
            groups = route(w.detach(), 16)
        e = F.normalize(w)
        mask = groups[:, None] == groups
        loss = ((e @ e.T - torch.eye(len(w)))[mask]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return groups


@torch.no_grad()
def probe(m, seed, r):
    torch.manual_seed(seed + 43700)
    pairs, q, t = sample(128, 256, 256, True)
    s = bank_encode(m, pairs, 16, r.expand(len(q), -1))
    e = F.normalize(m.embedding.weight)
    rates = m.score(m.write(e)).sigmoid()
    mask = (r[:, None] == r) & ~torch.eye(256, dtype=torch.bool)
    row = {"rate": rates.mean().item(), "overlap": (e @ e.T)[mask].square().mean().item()}
    y = q
    for d in range(1, 33):
        y = advance(t, y)
        if d in (1, 8, 32):
            row[str(d)] = int((hard_lookup(m, s, q, d, r.expand(len(q), -1)) == y).sum())
    return row


def main():
    torch.set_num_threads(1)
    rows = []
    for seed in range(5):
        torch.manual_seed(seed)
        fresh = RelationState(32, 256)
        trained, _ = fit(32, seed, SimpleNamespace(device="cpu", steps=160))
        for name, emb, rate in [
            ("frozen", fresh, fresh),
            ("trained", trained, trained),
            ("embedding_only", trained, fresh),
            ("writer_only", fresh, trained),
        ]:
            m = RelationState(32, 256)
            m.load_state_dict(rate.state_dict())
            m.embedding.load_state_dict(emb.embedding.state_dict())
            for routing, r in [
                ("fixed", torch.arange(256) % 16),
                ("geometry", route(m.embedding.weight.detach(), 16)),
            ]:
                rows.append([seed, name, routing, probe(m, seed, r)])
        groups = regularize(trained)
        rows.append([seed, "repair", "geometry", probe(trained, seed, groups)])
        if seed == 0:
            Path(__file__).with_name("repair.json").write_text(
                json.dumps(
                    {
                        "route": groups.tolist(),
                        "weights": {k: v.tolist() for k, v in trained.state_dict().items()},
                    }
                )
            )
        print(seed, flush=True)
    Path(__file__).with_name("swaps.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
