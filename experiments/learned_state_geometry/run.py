"""Evidence-conditioned two-coordinate operators, with hard path-state transport.

No coefficient/operator-family label is given to the learner. Coordinates, support
pairs grouped by operation, and the operation sequence are supplied. This is a
controlled transition task, not open-domain cognition.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

OUT = Path(__file__).parent
N = 4
STATES = N * N
OPS = 2
SUPPORT = 6
COORD = np.stack(np.unravel_index(np.arange(STATES), (N, N)), -1)
# Determinant parity and a fixed holdout of whole coefficient matrices.
MATRICES = np.array(list(itertools.product(range(N), repeat=4))).reshape(-1, 2, 2)
HELD = (MATRICES.reshape(-1, 4) @ np.array([1, 3, 7, 11])) % 5 == 0
SING = (MATRICES[:, 0, 0] * MATRICES[:, 1, 1] - MATRICES[:, 0, 1] * MATRICES[:, 1, 0]) % 2 == 0
TRAIN_IDS = np.flatnonzero(~HELD)
HELD_IDS = np.flatnonzero(HELD & SING)


class GeometryOperator(nn.Module):
    """Generate a new episode-local transition from each support set."""

    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(N, 12)
        self.encoder = nn.Sequential(nn.Linear(48, 64), nn.GELU(), nn.Linear(64, 64))
        self.decoder = nn.Sequential(nn.Linear(88, 96), nn.GELU(), nn.Linear(96, STATES))
        self.register_buffer("coords", torch.tensor(COORD), persistent=False)

    def kernel(self, support, factorized):
        # Evidence-conditioned map. Shared coordinate embeddings, no law bank.
        coords = self.coords[support]
        context = self.encoder(self.embedding(coords).flatten(-3)).mean(-2)
        x = self.embedding(self.coords).flatten(-2)
        x = x[None, None].expand(*context.shape[:2], -1, -1)
        logits = self.decoder(torch.cat((context[:, :, None].expand(-1, -1, STATES, -1), x), -1))
        if factorized:
            joint = logits.reshape(*logits.shape[:-1], N, N)
            a = joint.logsumexp(-1).softmax(-1)
            b = joint.logsumexp(-2).softmax(-1)
            p = (a[..., :, None] * b[..., None, :]).flatten(-2)
        else:
            p = logits.softmax(-1)
        # Both arms get the same exact support evidence. Absent states remain learned.
        keys, values = support.unbind(-1)
        known = F.one_hot(keys, STATES).float()
        exact = torch.einsum("bosi,bosj->boij", known, F.one_hot(values, STATES).float())
        return torch.where(known.sum(-2)[..., None] > 0, exact, p)

    def forward(self, support, start, chain, mode):
        k = self.kernel(support, mode != "joint")
        h = F.one_hot(start, STATES).float()
        row = torch.arange(start.shape[0], device=start.device)
        for i, op in enumerate(chain.unbind(-1)):
            h = torch.bmm(h[:, None], k[row, op]).squeeze(1)
            if mode == "path" and i + 1 < chain.shape[1]:
                # Keep deterministic state on forward path; backpropagate surrogate.
                hard = F.one_hot(h.argmax(-1), STATES).to(h.dtype)
                h = h + (hard - h).detach()
        return h


def generate(rng, count, depth, family, train=False):
    ids = rng.choice(HELD_IDS if family == "held_nonbijective" else TRAIN_IDS, size=(count, OPS))
    matrix = MATRICES[ids]
    bias = rng.integers(N, size=(count, OPS, 2))
    cross = (
        rng.integers(1, N, size=(count, OPS, 2))
        if family == "cross"
        else np.zeros((count, OPS, 2), int)
    )
    outputs = (
        np.einsum("boij,sj->bosi", matrix, COORD)
        + bias[:, :, None, :]
        + cross[:, :, None, :] * (COORD[:, 0] * COORD[:, 1])[None, None, :, None]
    ) % N
    maps = outputs[..., 0] * N + outputs[..., 1]
    keys = np.empty((count, OPS, SUPPORT), dtype=np.int64)
    for i in range(count):
        for j in range(OPS):
            while True:
                key = rng.choice(STATES, SUPPORT, replace=False)
                bucket = int(np.sum(1 << key)) % 5
                if (bucket != 0) == train:
                    keys[i, j] = key
                    break
    values = np.take_along_axis(maps, keys, -1)
    support = np.stack((keys, values), -1)
    chain = rng.integers(OPS, size=(count, depth))
    row = np.arange(count)
    starts = np.array(
        [
            rng.choice(np.setdiff1d(np.arange(STATES), keys[i, chain[i, 0]]), 2, replace=False)
            for i in range(count)
        ]
    )
    h = starts.copy()
    no_lookup = np.ones_like(h, dtype=bool)
    for op in chain.T:
        no_lookup &= (h[..., None] != keys[row, op, None, :]).all(-1)
        h = maps[row[:, None], op[:, None], h]
    return support, starts, chain, h, no_lookup


# Exact known-family comparator: independent coordinate polynomial rows, enumerate
# all admissible observed mappings, and only act if each row is identified.
COEFF = np.array(list(itertools.product(range(N), repeat=4)))
FEATURES = np.column_stack((COORD, np.ones(STATES, int), COORD[:, 0] * COORD[:, 1]))
CANDIDATE = (COEFF @ FEATURES.T) % N


def analytic(support, starts, chain, family):
    cand = CANDIDATE if family == "cross" else CANDIDATE[COEFF[:, -1] == 0]
    count = len(support)
    maps = np.zeros((count, OPS, STATES), dtype=int)
    exact = np.ones((count, OPS), dtype=bool)
    for i in range(count):
        for j in range(OPS):
            keys, values = support[i, j].T
            coords = COORD[values]
            selected = []
            for k in range(2):
                consistent = cand[(cand[:, keys] == coords[:, k]).all(-1)]
                if len(consistent) == 0 or not (consistent == consistent[0]).all():
                    exact[i, j] = False
                selected.append(consistent[0] if len(consistent) else np.zeros(STATES, int))
            maps[i, j] = selected[0] * N + selected[1]
    row = np.arange(count)
    h = starts.copy()
    valid = np.ones(count, dtype=bool)
    for op in chain.T:
        valid &= exact[row, op]
        h = maps[row[:, None], op[:, None], h]
    return h, valid


def tensors(*a):
    return [torch.from_numpy(np.ascontiguousarray(x)) for x in a]


def evaluate(model, seed, mode):
    rng = np.random.default_rng(seed + 2000)
    digest = hashlib.sha256()
    rows = []
    with torch.no_grad():
        for family in ("seen", "held_nonbijective", "cross"):
            for depth in (1, 4, 8, 16):
                support, start, chain, out, novel = generate(rng, 256, depth, family)
                for a in (support, start, chain, out, novel):
                    digest.update(a.tobytes())
                distinct = out[:, 0] != out[:, 1]
                sup, x, c = tensors(
                    np.repeat(support, 2, 0), start.reshape(-1), np.repeat(chain, 2, 0)
                )
                modes = {}
                for m in ("joint", "factorized", "path"):
                    p = model(sup, x, c, m)
                    pred = p.argmax(-1).numpy().reshape(-1, 2)
                    good = pred == out
                    conf = p.max(-1).values.numpy().reshape(-1, 2)
                    accept = conf >= 0.9
                    modes[m] = {
                        "correct": int(good.sum()),
                        "pairs": int(good.all(-1).sum()),
                        "distinct_pairs": int((good.all(-1) & distinct).sum()),
                        "distinct_total": int(distinct.sum()),
                        "novel_correct": int((good & novel).sum()),
                        "novel_total": int(novel.sum()),
                        "accepted": int(accept.sum()),
                        "wrong_accepted": int((accept & ~good).sum()),
                        "nll": float(
                            F.nll_loss(p.clamp_min(1e-9).log(), torch.from_numpy(out.reshape(-1)))
                        ),
                    }
                analytic_out, valid = analytic(support, start, chain, family)
                rows.append(
                    {
                        "family": family,
                        "depth": depth,
                        "n": out.size,
                        "primary": mode,
                        "metrics": modes,
                        "analytic_correct": int(((analytic_out == out) & valid[:, None]).sum()),
                        "analytic_coverage": int(valid.sum() * 2),
                    }
                )
    return digest.hexdigest(), rows


def train(seed, mode, steps):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 1000)
    model = GeometryOperator()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    digest = hashlib.sha256()
    losses = []
    for i in range(steps):
        depth = 1 + i % 3
        support, start, chain, out, novel = generate(rng, 48, depth, "seen", train=True)
        for a in (support, start, chain, out, novel):
            digest.update(a.tobytes())
        sup, x, c = tensors(np.repeat(support, 2, 0), start.reshape(-1), np.repeat(chain, 2, 0))
        p = model(sup, x, c, mode)
        loss = F.nll_loss(p.clamp_min(1e-9).log(), torch.from_numpy(out.reshape(-1)))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    manifest, results = evaluate(model, seed, mode)
    np.savez_compressed(
        OUT / f"{seed}_{mode}.npz", **{k: v.detach().numpy() for k, v in model.state_dict().items()}
    )
    return {
        "seed": seed,
        "mode": mode,
        "updates": steps,
        "episodes": 48 * steps,
        "endpoint_queries": 96 * steps,
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_sha256": digest.hexdigest(),
        "test_sha256": manifest,
        "loss_first": float(np.mean(losses[:30])),
        "loss_last": float(np.mean(losses[-30:])),
        "panels": results,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=360)
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = []
    for seed in (1511, 1523, 1531):
        for mode in ("joint", "factorized", "path"):
            row = train(seed, mode, args.steps)
            rows.append(row)
            print(seed, mode, row["loss_last"], flush=True)
            (OUT / "results.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
