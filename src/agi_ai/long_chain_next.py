"""Learn a stop decision on retained-pair reads; optionally guard missing keys/cycles."""
import torch
from torch import nn

from agi_ai.pair_memory import lookup_latest, read_pairs


class StopHead(nn.Module):
    """Two parameters; self-mass or max-mass ablation with equal capacity."""

    def __init__(self, self_mass=True):
        super().__init__()
        self.self_mass = self_mass
        self.linear = nn.Linear(1, 1)

    def forward(self, probabilities, current):
        if self.self_mass:
            score = probabilities.gather(1, current[:, None])
        else:
            score = probabilities.amax(1, keepdim=True)
        return self.linear(score).flatten()


@torch.no_grad()
def traverse(embedding, pairs, start, kind, head=None, *, cap=128, guarded=False):
    """Unknown-depth rollout; head=None is exact discretized latest-key reference.

    guarded checks exact key presence and cycles using external identity.
    Returns result (-1 for abstention), hop count, and reason (1 stop,
    2 missing, 3 cycle, 4 horizon). No true endpoint or depth is passed.
    """
    if cap < 1 or start.shape != kind.shape or start.shape != (len(pairs),):
        raise ValueError("invalid traversal input")
    current = start.clone()
    reason = torch.zeros_like(start)
    count = torch.zeros_like(start)
    seen = torch.zeros((len(start), 128), dtype=torch.bool, device=start.device)
    rows = torch.arange(len(start), device=start.device)
    for _ in range(cap):
        active = reason == 0
        if not active.any():
            break
        query = current + 128 * kind
        known, found = lookup_latest(pairs, query)
        if head is None:
            stop = known == current
            target = known.clamp_min(0)
        else:
            probability = read_pairs(embedding, pairs, embedding[query], 128, 24)
            stop = head(probability, current) >= 0
            target = probability.argmax(1)
        if guarded or head is None:
            reason = torch.where(active & ~found, 2, reason)
            reason = torch.where((reason == 0) & seen[rows, current], 3, reason)
        reason = torch.where((reason == 0) & stop, 1, reason)
        active = reason == 0
        seen[rows, current] |= active
        count += active
        current = torch.where(active, target, current)
    reason = torch.where(reason == 0, 4, reason)
    return torch.where(reason == 1, current, -1), count, reason
