"""Learned relational addressing from changing anonymous observations."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

OUT = Path(__file__).parent


def examples(rng, batch, n=6, depth=2, novel=False, counter=False):
    # Disjoint name pairs, all individual characters shared.
    pool = np.array([(a, b) for a in range(16) for b in range(16)
                     if (a+b) % 2 == int(novel)])
    symbols, rows, qs, starts, targets, old_targets, changed = [], [], [], [], [], [], []
    for _ in range(batch):
        names = pool[rng.choice(len(pool), n+2, replace=False)]
        prior = rng.integers(n, size=(2, n))
        current = prior.copy()
        updates = [(int(k)//n, int(k)%n) for k in rng.choice(2*n, n, replace=False)]
        # All old facts are observed, and exactly n updates follow.
        old_order = rng.permutation(2*n)
        obs = [[k % n, n+k//n, prior[k//n, k % n]] for k in old_order]
        for op, src in updates:
            current[op, src] = (current[op, src] + rng.integers(1, n)) % n
            obs.append([src, n+op, current[op, src]])
        if counter:
            op, src = updates[-1]
            start = src
            chain = [op]
        else:
            start = int(rng.integers(n))
            chain = rng.integers(2, size=depth)
        dest, old = start, start
        for op in chain:
            dest = current[op, dest]
            old = prior[op, old]
        changed.append(int((dest+1) % n))
        symbols.append(names[:n])
        rows.append(names[np.asarray(obs)])
        qs.append(names[n+np.asarray(chain)])
        starts.append(names[start])
        targets.append(dest)
        old_targets.append(old)
    return tuple(torch.tensor(np.array(a), dtype=torch.long) for a in
                 (symbols, rows, qs, starts, targets, old_targets, changed))


class Address(nn.Module):
    def __init__(self, dim=24):
        super().__init__()
        self.first = nn.Embedding(16, dim)
        self.second = nn.Embedding(16, dim)
        self.key = nn.Linear(2*dim, dim)
        self.query = nn.Linear(2*dim, dim)
        self.out = nn.Linear(dim, dim)
        self.candidate = nn.Linear(dim, dim)
        self.recency = nn.Parameter(torch.zeros(()))

    def name(self, x):
        return self.first(x[..., 0]) + self.second(x[..., 1])

    def forward(self, candidates, rows, qs, start, timed=True):
        c = self.name(candidates)
        facts = self.name(rows)
        qops = self.name(qs)
        k = self.key(facts[:, :, :2].flatten(2))
        v = facts[:, :, 2]
        state = self.name(start)
        chronology = torch.linspace(-1, 1, rows.shape[1], device=rows.device)
        for j in range(qs.shape[1]):
            q = self.query(torch.cat([state, qops[:, j]], -1))
            scores = (q[:, None]*k).sum(-1) / k.shape[-1]**0.5
            if timed:
                scores = scores + self.recency*chronology
            state = torch.bmm(scores.softmax(-1)[:, None], v).squeeze(1)
        return torch.einsum("bd,bnd->bn", self.out(state), self.candidate(c))


def table(c, rows, ops, starts, first=False):
    result = []
    for names, obs, chain, start in zip(c.tolist(), rows.tolist(),
                                        ops.tolist(), starts.tolist(), strict=True):
        memory = {}
        for source, relation, target in obs:
            key = (tuple(source), tuple(relation))
            if not first or key not in memory:
                memory[key] = tuple(target)
        node = tuple(start)
        for relation in chain:
            node = memory[node, tuple(relation)]
        result.append(names.index(list(node)))
    return torch.tensor(result)


def score(model, seed, n, depth, novel, timed, counter=False, count=512):
    data = examples(np.random.default_rng(seed), count, n, depth, novel, counter)
    c, rows, ops, starts, y, _, changed = data
    with torch.no_grad():
        pred = model(c, rows, ops, starts, timed).argmax(-1)
        result = {"correct": int((pred == y).sum()), "total": count,
                  "first_write_table": int((table(c, rows, ops, starts, True) == y).sum()),
                  "last_write_table": int((table(c, rows, ops, starts) == y).sum())}
        if counter:
            other = rows.clone()
            other[:, -1, 2] = c[torch.arange(count), changed]
            cf = model(c, other, ops, starts, timed).argmax(-1)
            result["counterfactual_correct"] = int((cf == changed).sum())
            result["both_correct"] = int(((pred == y) & (cf == changed)).sum())
            result["table_both"] = int(((table(c, rows, ops, starts) == y) &
                                        (table(c, other, ops, starts) == changed)).sum())
    return result


def main():
    torch.set_num_threads(1)
    results = []
    for seed in (1161, 1163, 1171):
        for timed in (False, True):
            torch.manual_seed(seed)
            model = Address()
            opt = torch.optim.AdamW(model.parameters(), lr=0.002)
            rng = np.random.default_rng(seed)
            for step in range(600):
                c, rows, ops, starts, y, _, _ = examples(rng, 32, depth=1+step%2)
                loss = F.cross_entropy(model(c, rows, ops, starts, timed), y)
                opt.zero_grad()
                loss.backward()
                opt.step()
            arm = {"seed": seed, "timed": timed, "updates": 600,
                       "parameters": sum(p.numel() for p in model.parameters()),
                       "recency": float(model.recency.detach()), "panels": {}}
            for novel in (False, True):
                for n in (6, 10):
                    for depth in (1, 2, 4, 8):
                        label = f"n{n}_d{depth}_novel{int(novel)}"
                        arm["panels"][label] = score(model, seed+10000+n*100+depth,
                                                     n, depth, novel, timed)
                    label = f"n{n}_counter_novel{int(novel)}"
                    arm["panels"][label] = score(model, seed+20000+n, n, 1,
                                                 novel, timed, True)
            results.append(arm)
            np.savez_compressed(OUT/f"weights_{seed}_{int(timed)}.npz",
                                **{k: v.detach().numpy() for k, v in
                                   model.state_dict().items()})
            print(seed, timed, arm["panels"]["n6_d1_novel0"], flush=True)
            (OUT/"results.json").write_text(json.dumps(results, indent=2)+"\n")


if __name__ == "__main__":
    main()
