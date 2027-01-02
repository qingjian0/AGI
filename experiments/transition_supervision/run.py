"""Matched local transition supervision for composable induced kernels."""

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

N = 12
OPS = 3
K = 5
OUT = Path(__file__).parent
TRAIN = (0, 1, 2, 4, 5, 6, 7, 8, 10, 11)
HELD = (3, 9)
SUPPORT = np.array(list(itertools.combinations(range(N), K)))
MASK = (SUPPORT * (np.arange(K) + 1)).sum(1) % 5 == 0


class Inducer(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(N, 24)
        self.pair = nn.Sequential(nn.Linear(48, 96), nn.GELU(), nn.Linear(96, 96))
        self.kernel = nn.Sequential(nn.Linear(96, 128), nn.GELU(), nn.Linear(128, N * N))

    def kernels(self, ex):
        return self.kernel(self.pair(self.embed(ex).flatten(-2)).mean(-2)).reshape(-1, OPS, N, N)

    def forward(self, ex, starts, chain):
        logits = self.kernels(ex)
        p = logits.softmax(-1)
        h = F.one_hot(starts, N).float()
        row = torch.arange(len(ex))
        for op in chain.unbind(-1):
            h = torch.bmm(h[:, None], p[row, op]).squeeze(1)
        return h.clamp_min(1e-12).log(), logits


def generate(rng, count, depth, family, training=False):
    slopes = rng.choice(TRAIN if family != "held" else HELD, (count, OPS))
    shift = rng.integers(N, size=(count, OPS))
    keys = SUPPORT[~MASK if training else MASK][
        rng.integers((~MASK if training else MASK).sum(), size=(count, OPS))
    ]
    values = (slopes[..., None] * (keys**2 if family == "square" else keys) + shift[..., None]) % N
    ex = np.stack((keys, values), -1)
    chain = rng.integers(OPS, size=(count, depth))
    row = np.arange(count)
    allowed = np.argsort(
        (np.arange(N)[None, :, None] == keys[row, chain[:, 0], None, :]).any(-1), axis=1
    )[:, : N - K]
    positions = rng.random((count, N - K)).argsort(axis=1)[:, :2]
    starts = np.take_along_axis(allowed, positions, axis=1)
    traces = [starts]
    for op in chain.T:
        prev = traces[-1]
        traces.append(
            (
                slopes[row, op, None] * (prev**2 if family == "square" else prev)
                + shift[row, op, None]
            )
            % N
        )
    return ex, starts, chain, np.stack(traces, -1)


def baseline(ex, starts, chain):
    """Affine and quadratic candidate family, enumerate only evidence-compatible tables."""
    tables = np.unique(
        np.array(
            [
                (a * (np.arange(N) ** power) + b) % N
                for power in (1, 2)
                for a in range(N)
                for b in range(N)
            ]
        ),
        axis=0,
    )
    possible = (tables[:, ex[..., 0]] == ex[..., 1]).all(-1).transpose(1, 2, 0)
    out = np.zeros_like(starts)
    valid = np.ones_like(starts, dtype=bool)
    for i in range(len(ex)):
        for j in range(2):
            s = {int(starts[i, j])}
            for op in chain[i]:
                candidates = tables[possible[i, op]]
                if not len(candidates):
                    s = set()
                    break
                s = {int(y) for y in candidates[:, list(s)].flatten()}
            valid[i, j] = len(s) == 1
            if s:
                out[i, j] = min(s)
    return out, valid


def tensor(x):
    return torch.from_numpy(x).long()


def evaluate(model, batches):
    panels = []
    with torch.no_grad():
        for (family, depth), (ex, starts, chain, trace) in batches.items():
            y, logits = model(
                tensor(np.repeat(ex, 2, axis=0)),
                tensor(starts.flatten()),
                tensor(np.repeat(chain, 2, axis=0)),
            )
            expected = trace[..., -1]
            pred = y.argmax(-1).numpy().reshape(expected.shape)
            # Evaluate local transition inference along all independent held traces.
            row = torch.arange(len(ex) * 2)[:, None]
            local = logits[
                row, tensor(np.repeat(chain, 2, axis=0)), tensor(trace[..., :-1].reshape(-1, depth))
            ].argmax(-1)
            local_correct = (local == tensor(trace[..., 1:].reshape(-1, depth))).sum().item()
            base, valid = baseline(ex, starts, chain)
            correct = pred == expected
            changed = expected[:, 0] != expected[:, 1]
            panels.append(
                {
                    "family": family,
                    "depth": depth,
                    "queries": int(correct.size),
                    "correct": int(correct.sum()),
                    "pair_correct": int(correct.all(1).sum()),
                    "pairs": len(ex),
                    "changed_pairs": int(changed.sum()),
                    "changed_pair_correct": int((correct.all(1) & changed).sum()),
                    "local_total": correct.size * depth,
                    "local_correct": local_correct,
                    "analytic_correct": int(((base == expected) & valid).sum()),
                    "analytic_abstain": int((~valid).sum()),
                }
            )
    return panels


def run(seed, mode, steps):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 1000)
    model = Inducer()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    hashes = hashlib.sha256()
    losses = []
    for step in range(steps):
        ex, starts, chain, trace = generate(rng, 64, 1 + step % 3, "seen", True)
        for value in (ex, starts, chain, trace):
            hashes.update(value.tobytes())
        ex, starts, chain, trace = map(tensor, (ex, starts, chain, trace))
        out, logits = model(ex, starts[:, 0], chain)
        final = F.nll_loss(out, trace[:, 0, -1])
        row = torch.arange(64)[:, None]
        local = logits[row, chain, trace[:, 0, :-1]]
        target = trace[:, 0, 1:]
        if mode == "shuffle":
            target = target.roll(1, 0)
        aux = F.cross_entropy(local.flatten(0, 1), target.flatten())
        loss = final + (0 if mode == "final" else 0.5) * aux
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach()))
    test_rng = np.random.default_rng(seed + 2000)
    batches = {
        (f, d): generate(test_rng, 256, d, f)
        for f in ("seen", "held", "square")
        for d in (1, 4, 8, 16)
    }
    test_hash = hashlib.sha256(
        b"".join(a.tobytes() for b in batches.values() for a in b)
    ).hexdigest()
    panels = evaluate(model.eval(), batches)
    np.savez_compressed(
        OUT / f"weights_{seed}_{mode}.npz",
        **{k: v.detach().numpy() for k, v in model.state_dict().items()},
    )
    return {
        "seed": seed,
        "mode": mode,
        "steps": steps,
        "parameters": sum(p.numel() for p in model.parameters()),
        "episodes": 64 * steps,
        "train_hash": hashes.hexdigest(),
        "test_hash": test_hash,
        "loss_first": float(np.mean(losses[:20])),
        "loss_last": float(np.mean(losses[-20:])),
        "panels": panels,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=600)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = []
    for seed in (701, 709):
        for mode in ("final", "local", "shuffle"):
            result.append(run(seed, mode, args.steps))
            print(seed, mode, result[-1]["loss_last"], flush=True)
            (OUT / "results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
