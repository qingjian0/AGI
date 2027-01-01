"""Optional shared latest-pair read path for all three Core tasks."""
import torch
from torch.nn import functional as F

from agi_ai.compiled_pair_attention import LatestPairs
from agi_ai.core import Core
from agi_ai.pair_memory import read_pairs


class IndexedCore(Core):
    """Same stored parameters, different state and explicit overwrite prior.

    Byte, graph and rule heads use the same soft associative read. This
    state retains discrete symbol identities, not an autonomous memory.
    The original writer parameters are unused in this experiment.
    """

    def __init__(self, width, *, compiled=True, stop_mass=False):
        super().__init__(width)
        self.compiled = compiled
        self.stop_mass = stop_mass

    def encode(self, pairs, additive=False, **kwargs):
        if additive or kwargs:
            raise ValueError("indexed state requires a completed latest-write episode")
        return LatestPairs.compile(pairs, 256, 256) if self.compiled else pairs

    def distribution(self, state, e, q):
        if self.compiled:
            return state.read(e, q)
        if q.ndim == 2:
            return read_pairs(e, state, q, 256, latest_only=True)
        return torch.stack([read_pairs(e, state, v, 256, latest_only=True)
                            for v in q.unbind(1)], 1)

    def lookup(self, state, q, hops):
        if hops < 1:
            raise ValueError("positive depth required")
        e = F.normalize(self.embedding.weight, dim=-1)
        h = F.embedding(q, e)
        for _ in range(hops):
            probability = self.distribution(state, e, h)
            h = probability @ e
        # Fixed small uniform floor: let the byte decoder predict genuinely
        # absent values. This is a distinct memory semantics, not delta parity.
        return (probability + 1 / 256).log()

    def edge(self, state, node, kind):
        if not self.stop_mass:
            return super().edge(state, node, kind)
        e = F.normalize(self.embedding.weight, dim=-1)
        probability = self.distribution(state, e, F.embedding(node + 128 * kind, e))
        logits = (probability + 1 / 256).log()[:, :128]
        # Supplied graph self-loop semantics, learned 2-parameter stop head.
        stop_feature = 12 * (probability.gather(1, node[:, None]) - .5)
        return logits, self.stop(stop_feature).flatten()

    def infer(self, pairs, q):
        state = self.encode(pairs)
        e = F.normalize(self.embedding.weight, dim=-1)
        p = self.distribution(state, e, e[64:72].expand(len(pairs), -1, -1))
        reads = p[..., 1] - p[..., 0]
        return self.rule(torch.cat([reads, F.one_hot(q, 8).float()], 1))

    @staticmethod
    def state_bytes(state):
        if isinstance(state, LatestPairs):
            return state.payload_bytes
        return state.numel() * state.element_size()
