"""Compile a frozen model's discrete graph decisions, without using answer labels.

Valid only for a fixed observed episode, weights, relation type and hard
argmax/stop semantics. This does not accelerate soft, evolving-state inference.
"""
from dataclasses import dataclass

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class HardRollout:
    successor: torch.Tensor
    halt: torch.Tensor

    def __post_init__(self):
        a, h = self.successor, self.halt
        if (a.ndim != 2 or not a.numel() or a.dtype != torch.long
                or h.shape != a.shape or h.dtype != torch.bool
                or a.device != h.device or ((a < 0) | (a >= a.shape[1])).any()):
            raise ValueError("invalid frozen decision table")

    @property
    def payload_bytes(self):
        return sum(t.numel() * t.element_size() for t in (self.successor, self.halt))

    def run(self, start, steps, *, stop=True):
        """Return endpoints and earliest stop iteration (-1 if not stopped).

        Binary composition evaluates O(log steps) whole table operations.
        No additional table persists after the call.
        """
        if (not isinstance(steps, int) or steps < 0 or steps >= 2**62
                or start.ndim != 2 or start.shape[0] != self.successor.shape[0]
                or start.dtype != torch.long or start.device != self.successor.device
                or ((start < 0) | (start >= self.successor.shape[1])).any()):
            raise ValueError("invalid starting nodes or step budget")
        nodes = torch.arange(self.successor.shape[1], device=start.device).expand_as(self.successor)
        halted = self.halt if stop else torch.zeros_like(self.halt)
        nxt = torch.where(halted, nodes, self.successor)
        first = torch.where(halted, torch.zeros_like(nxt), torch.full_like(nxt, -1))
        current, when = start, torch.full_like(start, -1)
        width, consumed = 1, 0
        while steps:
            if steps & 1:
                event = first.gather(1, current)
                when = torch.where((when < 0) & (event >= 0), consumed + event, when)
                current = nxt.gather(1, current)
                consumed += width
            steps >>= 1
            if steps:
                second = first.gather(1, nxt)
                first = torch.where(first >= 0, first,
                                    torch.where(second >= 0, width + second, second))
                nxt = nxt.gather(1, nxt)
                width *= 2
        return current, when


@torch.no_grad()
def compile_core(model, state, kind, *, chunk=32):
    """Vectorized inference of all 128 possible next-node/stop decisions.

    Supports the existing Core delta or compiled IndexedCore state only.
    Every decision comes from the trained model, not the pairs' true edges.
    """
    from agi_ai.compiled_pair_attention import LatestPairs
    from agi_ai.core import Core
    from agi_ai.indexed_core import IndexedCore

    if (type(model) not in (Core, IndexedCore) or kind.ndim != 1
            or kind.dtype != torch.long or ((kind < 0) | (kind > 1)).any()
            or not 1 <= chunk <= 128):
        raise ValueError("unsupported model or query")
    indexed = isinstance(model, IndexedCore)
    if indexed and (not model.compiled or not isinstance(state, LatestPairs)):
        raise ValueError("compiled indexed state required")
    batch = state.keys.size(0) if indexed else state.size(0)
    if kind.size(0) != batch:
        raise ValueError("state batch mismatch")
    e = F.normalize(model.embedding.weight, dim=-1)
    ends, flags = [], []
    for lo in range(0, 128, chunk):
        nodes = torch.arange(lo, min(128, lo + chunk), device=kind.device).expand(batch, -1)
        q = F.embedding(nodes + 128 * kind[:, None], e)
        if indexed:
            probability = state.read(e, q)
            logits = (probability + 1/256).log()[..., :128]
            stop_feature = (12 * (probability.gather(2, nodes[..., None]) - .5)
                            if model.stop_mass else logits.gather(2, nodes[..., None]))
        else:
            logits = (12 * q.bmm(state) @ e.T)[..., :128]
            stop_feature = logits.gather(2, nodes[..., None])
        ends.append(logits.argmax(-1))
        flags.append(model.stop(stop_feature).squeeze(-1) > 0)
    return HardRollout(torch.cat(ends, 1), torch.cat(flags, 1))
