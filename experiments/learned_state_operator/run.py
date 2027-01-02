"""Induce a stochastic state operator from observed transition examples (CPU)."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

N = 11
OPS = 3
SUPPORT = 5
TRAIN_A = (1, 2, 3, 4, 5, 6, 8, 10)
HELD_A = (7, 9)
OUT = Path(__file__).parent


class InducedOperator(nn.Module):
    """Shared pair encoder -> episode-local kernel -> compositional state update.

    Both recurrent variants use exactly the same learned tensor generators.
    Stochastic mode constrains each kernel row to a categorical transition.
    Dense mode instead uses unrestricted tanh recurrence and final softmax.
    This is a candidate for a latent recurrent core, not a raw-language parser.
    """

    def __init__(self, structured: bool):
        super().__init__()
        self.structured = structured
        self.embedding = nn.Embedding(N, 24)
        self.pair = nn.Sequential(nn.Linear(48, 96), nn.GELU(), nn.Linear(96, 96))
        self.kernel = nn.Sequential(nn.Linear(96, 128), nn.GELU(), nn.Linear(128, N*N))

    def forward(self, examples, x, chain):
        context = self.pair(self.embedding(examples).flatten(-2)).mean(-2)
        kernel = self.kernel(context).reshape(-1, OPS, N, N)
        h = F.one_hot(x, N).float()
        if self.structured:
            kernel = kernel.softmax(-1)
        else:
            kernel = kernel / N**0.5
        row = torch.arange(x.shape[0], device=x.device)
        for op in chain.unbind(-1):
            h = torch.bmm(h[:, None], kernel[row, op]).squeeze(1)
            if not self.structured:
                h = torch.tanh(h)
        if self.structured:
            return h.clamp_min(1e-12).log()
        return h * 5


def generate(rng, count, depth, family, train=False):
    """Support keys are split by their bitmask; query keys are not support keys."""
    aa = rng.choice(TRAIN_A if family == "seen" else HELD_A, size=(count, OPS))
    bb = rng.integers(0, N, size=(count, OPS))
    if family == "nonlinear":
        aa = rng.choice(TRAIN_A + HELD_A, size=(count, OPS))
    keys = np.empty((count, OPS, SUPPORT), dtype=np.int64)
    for i in range(count):
        for j in range(OPS):
            while True:
                key = rng.choice(N, SUPPORT, replace=False)
                bucket = np.sum(1 << key) % 5
                if (bucket != 0) == train:
                    keys[i, j] = key
                    break
    base = keys**3 if family == "nonlinear" else keys
    values = (aa[..., None] * base + bb[..., None]) % N
    examples = np.stack([keys, values], axis=-1)
    chain = rng.integers(0, OPS, size=(count, depth))
    # Both starts are absent from demonstrations for first invoked operation.
    starts = np.array([rng.choice(np.setdiff1d(np.arange(N), keys[i, chain[i, 0]]),
                                 2, replace=False) for i in range(count)])
    outputs = starts.copy()
    no_lookup = np.ones((count, 2), dtype=bool)
    for k in range(depth):
        op = chain[:, k]
        row = np.arange(count)
        no_lookup &= (outputs[..., None] != keys[row, op, None, :]).all(-1)
        base = outputs**3 if family == "nonlinear" else outputs
        outputs = (aa[row, op, None] * base + bb[row, op, None]) % N
    assert np.all(outputs[:, 0] != outputs[:, 1])
    return examples, starts, chain, outputs, no_lookup


def tensors(*arrs):
    return [torch.from_numpy(np.asarray(x, dtype=np.int64)) for x in arrs]


def analytic(examples, starts, chain):
    """Strong affine-specific comparator; generator's hidden coefficients not given."""
    x, y = examples[..., 0], examples[..., 1]
    a = ((y[..., 1]-y[..., 0]) * np.array(
        [[pow(int(v % N), -1, N) for v in row] for row in x[..., 1]-x[..., 0]])) % N
    b = (y[..., 0] - a*x[..., 0]) % N
    consistent = (((a[..., None]*x+b[..., None]) % N) == y).all(-1)
    h = starts.copy()
    valid = np.ones(h.shape[0], dtype=bool)
    for k in range(chain.shape[1]):
        row, op = np.arange(h.shape[0]), chain[:, k]
        valid &= consistent[row, op]
        h = (h*a[row, op, None] + b[row, op, None]) % N
    return h, valid


def evaluate(model, batches):
    rows = []
    with torch.no_grad():
        for (family, depth), (ex, start, chain, out, no_lookup) in batches.items():
            n = len(ex)
            ex2, chain2 = np.repeat(ex, 2, axis=0), np.repeat(chain, 2, axis=0)
            y = model(*tensors(ex2, start.reshape(-1), chain2)).argmax(-1).numpy()
            correct = y.reshape(n, 2) == out
            ap, valid = analytic(ex, start, chain)
            ac = ap == out
            rows.append({"family": family, "depth": depth, "pairs": n,
                             "correct": int(correct.sum()), "pair_correct": int(correct.all(-1).sum()),
                             "no_lookup_total": int(no_lookup.sum()),
                             "no_lookup_correct": int((correct & no_lookup).sum()),
                             "analytic_correct": int((ac & valid[:, None]).sum()),
                             "analytic_abstain": int((~valid).sum())*2,
                             "analytic_pair_correct": int((ac.all(-1)&valid).sum())})
    return rows


def train(seed, structured, steps):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 1000)
    model = InducedOperator(structured)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    losses = []
    for i in range(steps):
        depth = 1 + i % 3
        ex, start, chain, out, _ = generate(rng, 64, depth, "seen", train=True)
        logits = model(*tensors(ex, start[:, 0], chain))
        loss = F.cross_entropy(logits, torch.from_numpy(out[:, 0]))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        losses.append(float(loss.detach()))
    tests = np.random.default_rng(seed + 2000)
    batches = {(f, d): generate(tests, 256, d, f)
               for f in ("seen", "held_affine", "nonlinear") for d in (1, 3, 4, 8, 16)}
    manifest = hashlib.sha256(b"".join(a.tobytes() for batch in batches.values()
                                       for a in batch)).hexdigest()
    mode = "kernel" if structured else "dense"
    np.savez_compressed(OUT / f"weights_{seed}_{mode}.npz",
                        **{k: v.detach().numpy() for k, v in model.state_dict().items()})
    return {"seed": seed, "mode": mode, "parameters": sum(p.numel() for p in model.parameters()),
                "steps": steps, "examples": 64*steps, "loss_first": float(np.mean(losses[:30])),
                "loss_last": float(np.mean(losses[-30:])), "test_manifest": manifest,
                "panels": evaluate(model.eval(), batches)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=900)
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = []
    for seed in (601, 607):
        for structured in (False, True):
            row = train(seed, structured, args.steps)
            rows.append(row)
            print(seed, row["mode"], row["loss_last"], flush=True)
    (OUT/"results.json").write_text(json.dumps(rows, indent=2)+"\n")


if __name__ == "__main__":
    main()
