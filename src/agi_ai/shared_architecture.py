"""Causal relational memory candidate for the shared raw-byte model.

A GRU creates contextual byte representations. A trainable pairwise binding
operator scores all preceding representations instead of compressing every
fact into one delta matrix. This increases state cost with sequence length;
it is a competing baseline, not a claim of novel attention mathematics.
"""
from torch import nn
from torch.nn import functional as F

from .unified_sequence import UnifiedSequence


class RelationalContext(nn.Module):
    """Persistent observed prefix represented by contextual keys and values.

    Each head computes r_i = sum_{j<=i} softmax(q_i k_j / sqrt(d)) v_j.
    A featurewise gate combines r_i with a projected current representation.
    The enclosing model compacts observed bytes before this operator runs.
    """

    def __init__(self, width, heads=4):
        super().__init__()
        if not isinstance(heads, int) or heads < 1 or width % heads:
            raise ValueError("heads must be a positive divisor of width")
        self.heads = heads
        self.qkv = nn.Linear(width, 3 * width)
        self.output = nn.Linear(width, width)
        self.local = nn.Linear(width, width)
        self.gate = nn.Linear(width, width)

    def forward(self, x, valid):
        batch, length, width = x.shape
        def split(t):
            return t.reshape(batch, length, self.heads, width // self.heads).transpose(1, 2)
        q, k, v = (split(t) for t in self.qkv(x).chunk(3, dim=-1))
        # UnifiedSequence compacts observations into a prefix, so absent
        # trailing positions are never attended by a valid query.
        r = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        r = r.transpose(1, 2).reshape(batch, length, width)
        gate = self.gate(x).sigmoid()
        out = gate * self.output(r) + (1 - gate) * self.local(x).tanh()
        return out * valid[..., None]


class SharedRelationalSequence(UnifiedSequence):
    """One model, one byte vocabulary, one shared causal output decoder."""

    def __init__(self, width=32, *, heads=4):
        super().__init__(width=width, memory=True)
        self.context = RelationalContext(width, heads)

    def advance(self, ids, state=None, mask=None):
        """This candidate has no incremental key/value cache implementation."""
        raise NotImplementedError("relational context requires an explicit prefix cache")
