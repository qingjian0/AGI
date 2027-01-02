"""Learn numeric event-state readout from frozen prequential evidence.

Frozen inherited predictors, learned recurrence and final outcome supervision.
No event count, duration, boundary or answer supplied to the recurrence.
"""
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.experience_structure.run import (
    EventSequence,
    counterfactual,
    episode,
    group_baseline,
)

OUT = Path(__file__).parent
PARENT = OUT.parent / "experience_structure"
SEEDS = (541, 547)
STEPS = 600
BATCH = 32


class EvidenceState(nn.Module):
    """Learn retention, increments and a numeric readout, not a counting algorithm."""

    def __init__(self, width=12):
        super().__init__()
        self.features = nn.Sequential(nn.Linear(2, width), nn.Tanh())
        self.retention = nn.Linear(width, width)
        self.increment = nn.Linear(width, width)
        self.readout = nn.Linear(width, 2)
        nn.init.constant_(self.retention.bias, 4.)

    def forward(self, evidence, valid):
        # Both arms receive two observation features and the same padding mask.
        hidden = self.features(evidence)
        keep = self.retention(hidden).sigmoid()
        add = self.increment(hidden)
        state = torch.zeros_like(add[:, 0])
        for t in range(add.size(1)):
            new = keep[:, t] * state + add[:, t]
            state = torch.where(valid[:, t, None], new, state)
        return self.readout(state)


@torch.no_grad()
def features(model, rows):
    """Each surprise feature uses the previous prediction and current observed byte.

    First observation has no prior: use zero and an explicit first-position bit.
    Omit the final query delimiter. Never construct answer-containing sequences.
    """
    out = []
    for start in range(0, len(rows), 64):
        prompts = [p[:-1] for p, _, _ in rows[start:start+64]]
        lengths = torch.tensor([len(p) for p in prompts])
        x = torch.zeros(len(prompts), int(lengths.max()), dtype=torch.long)
        valid = torch.arange(x.size(1))[None] < lengths[:, None]
        for i, p in enumerate(prompts):
            x[i, :len(p)] = torch.tensor(list(p))
        prior = model(x, valid)[:, :-1].log_softmax(-1)
        surprise = -prior.gather(-1, x[:, 1:, None]).squeeze(-1)
        entropy = -(prior.exp() * prior).sum(-1)
        for i, n in enumerate(lengths.tolist()):
            v = torch.stack([F.pad(surprise[i, :n-1], (1, 0)),
                             F.pad(entropy[i, :n-1], (1, 0))], -1) / 6
            first = torch.zeros(n, 1)
            first[0] = 1
            out.append(torch.cat([v, first], -1))
    return out


def pack(values, rows, arm):
    n = max(len(v) for v in values)
    x = torch.zeros(len(values), n, 2)
    valid = torch.zeros(len(values), n, dtype=torch.bool)
    y = torch.tensor([list(map(int, a.strip().split(b"/"))) for _, a, _ in rows],
                     dtype=torch.float32)
    for i, v in enumerate(values):
        x[i, :len(v)] = v[:, [0 if arm == "surprise" else 1, 2]]
        valid[i, :len(v)] = True
    return x, valid, y


@torch.no_grad()
def evaluate(model, values, rows, arm):
    predictions = []
    gold = []
    for start in range(0, len(rows), 64):
        x, valid, y = pack(values[start:start+64], rows[start:start+64], arm)
        predictions.append(model(x, valid))
        gold.append(y)
    predicted = torch.cat(predictions)
    actual = torch.cat(gold)
    rounded = predicted.round()
    correct = (rounded == actual).all(-1).tolist()
    return {
        "n": len(rows), "exact": sum(correct),
        "count_exact": int((rounded[:, 0] == actual[:, 0]).sum()),
        "duration_exact": int((rounded[:, 1] == actual[:, 1]).sum()),
        "mae": (predicted-actual).abs().mean(0).tolist(),
        "correct": correct, "predictions": predicted.tolist(),
        "gold": actual.tolist(),
        "group_baseline": sum(group_baseline(p) == a for p, a, _ in rows),
    }


def run():
    torch.set_num_threads(1)
    results = []
    for seed in SEEDS:
        frozen = EventSequence(content=True)
        path = PARENT/f"{seed}_content.npz"
        with np.load(path, allow_pickle=False) as w:
            frozen.load_state_dict({k: torch.from_numpy(w[k]) for k in w.files})
        frozen.eval()
        rng = random.Random(seed+700300)
        training = [episode(rng) for _ in range(2048)]
        train_values = features(frozen, training)
        rng = random.Random(seed+800300)
        panels = {k: [episode(rng, k) for _ in range(256)]
                  for k in ("train", "long", "many", "overlap")}
        original = [episode(rng) for _ in range(128)]
        panels["paired"] = [r for row in original for r in (row, counterfactual(row))]
        assert not {p for p, _, _ in training}.intersection(
            p for rows in panels.values() for p, _, _ in rows)
        panel_values = {k: features(frozen, v) for k, v in panels.items()}
        rr = random.Random(seed+900300)
        batches = [rr.sample(range(len(training)), BATCH) for _ in range(STEPS)]
        digest = hashlib.sha256()
        for p, a, _ in training:
            digest.update(p+b"\0"+a)
        digest.update(np.asarray(batches, dtype="<i8").tobytes())
        for arm in ("entropy", "surprise"):
            torch.manual_seed(seed+1)
            model = EvidenceState()
            opt = torch.optim.AdamW(model.parameters(), lr=.003)
            for indices in batches:
                x, valid, y = pack([train_values[i] for i in indices],
                                   [training[i] for i in indices], arm)
                opt.zero_grad(set_to_none=True)
                loss = F.smooth_l1_loss(model(x, valid), y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
                opt.step()
            scores = {k: evaluate(model, panel_values[k], v, arm)
                      for k, v in panels.items()}
            pair = scores["paired"]["correct"]
            scores["paired"]["both_correct"] = sum(a and b for a, b in zip(
                pair[::2], pair[1::2], strict=True))
            weight = OUT/f"{seed}_{arm}.npz"
            np.savez_compressed(weight, **{k: v.detach().numpy()
                                        for k, v in model.state_dict().items()})
            results.append({"seed": seed, "arm": arm, "updates": STEPS, "exposures": STEPS*BATCH,
                                "train_hash": digest.hexdigest(), "frozen_sha256": hashlib.sha256(
                                    path.read_bytes()).hexdigest(),
                                "weights_sha256": hashlib.sha256(weight.read_bytes()).hexdigest(),
                                "trainable_parameters": sum(p.numel() for p in model.parameters()),
                                "frozen_parameters": sum(p.numel() for p in frozen.parameters()),
                                "scores": scores})
            (OUT/"results.json").write_text(json.dumps({"rows": results,
                "updates": sum(r["updates"] for r in results), "torch": torch.__version__},
                separators=(",", ":"), allow_nan=False)+"\n")
            print(seed, arm, {k: v["exact"] for k, v in scores.items()},
                  scores["paired"]["both_correct"], flush=True)


if __name__ == "__main__":
    run()
