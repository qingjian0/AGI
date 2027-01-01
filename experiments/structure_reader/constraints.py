"""Decode distinct numeric positions jointly for the four learned roles."""

from itertools import permutations

import torch
from torch.nn import functional as F


@torch.no_grad()
def constrained(model, data):
    ids, digits, roles, labels = data
    choices = torch.tensor(list(permutations(range(5), 4)))
    exact = correct = 0
    for ix in torch.arange(len(ids)).split(64):
        logits, _ = model(ids[ix], digits[ix])
        numeric = digits[ix] >= 0
        if int(numeric.sum(1).max()) > 5 or int(numeric.sum(1).min()) < 4:
            raise ValueError("expected four or five numeric tokens")
        positions = numeric.int().argsort(dim=1, descending=True, stable=True)[:, :5]
        scores = logits.gather(2, positions[:, None, :].expand(-1, 4, -1))
        valid = numeric.gather(1, positions)[:, choices].all(2)
        joint = sum(scores[:, role, choices[:, role]] for role in range(4))
        joint = joint.masked_fill(~valid, -1e4)
        picked = positions.gather(1, choices[joint.argmax(1)])
        exact += int((picked == roles[ix]).all(1).sum())
        values = F.one_hot(digits[ix].clamp_min(0), 10).float()
        slots = values.gather(1, picked.unsqueeze(-1).expand(-1, -1, 10))
        pred = model.classifier(slots.flatten(1)).argmax(1)
        correct += int((pred == labels[ix]).sum())
    return {"n": len(ids), "all_pointers": exact, "correct": correct}
