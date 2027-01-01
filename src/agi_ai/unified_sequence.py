"""One causal byte model with shared recurrent representation and byte decoder.

No task ID/head, symbolic parser, hand-written answer computation or pretrained
parameters. The optional learned delta state replaces the second GRU layer.
"""
import torch
from torch import nn
from torch.nn import functional as F


class DeltaSequence(nn.Module):
    """Learnable associative memory read at each position in bounded blocks."""

    def __init__(self, width, block_size=16):
        super().__init__()
        self.block_size = block_size
        self.qkv = nn.Linear(width, 3 * width)
        self.rate = nn.Linear(width, 1)
        self.transform = nn.Linear(width, width)
        self.gate = nn.Linear(width, width)
        self.output = nn.Linear(width, width)

    def forward(self, x, valid):
        query, key, value = self.qkv(x).chunk(3, -1)
        query = F.normalize(query, dim=-1)
        key = F.normalize(key, dim=-1)
        value = value.tanh()
        beta = self.rate(x).sigmoid() * valid[..., None]
        state = x.new_zeros(x.shape[0], x.shape[-1], x.shape[-1])
        reads = []
        for i in range(0, x.shape[1], self.block_size):
            end = i + self.block_size
            k, v, q, b = key[:, i:end], value[:, i:end], query[:, i:end], beta[:, i:end]
            lower = (b * k.bmm(k.transpose(1, 2))).tril(-1)
            residual = torch.linalg.solve_triangular(
                lower, b * (v - k.bmm(state)), upper=False, unitriangular=True
            )
            reads.append(q.bmm(state) + q.bmm(k.transpose(1, 2)).tril().bmm(residual))
            state = state + k.transpose(1, 2).bmm(residual)
        read = torch.cat(reads, dim=1)
        gate = self.gate(x).sigmoid()
        # Learned competition between contextual state and current representation.
        return self.output(gate * read + (1 - gate) * self.transform(x).tanh())


class UnifiedSequence(nn.Module):
    """Map raw byte streams to next-byte logits, with one shared output head.

    `mask` denotes positions that are part of the observed stream. If it has
    holes, these positions are skipped, not treated as observed zeros. Masked
    positions return zero logits, and invalid values there are ignored.
    """

    def __init__(self, width=64, memory=True, *, block_size=16):
        super().__init__()
        if not isinstance(width, int) or not isinstance(block_size, int) or min(width, block_size) < 1:
            raise ValueError("positive width and block size required")
        self.memory = bool(memory)
        self.embedding = nn.Embedding(256, width)
        self.recurrent = nn.GRU(width, width, batch_first=True)
        self.context = (DeltaSequence(width, block_size)
                        if self.memory else nn.GRU(width, width, batch_first=True))
        self.norm = nn.LayerNorm(width)
        self.decoder = nn.Linear(width, 256)

    def forward(self, ids, mask=None):
        if ids.ndim != 2 or ids.dtype != torch.long or not ids.numel():
            raise ValueError("nonempty long byte matrix required")
        if mask is None:
            mask = torch.ones_like(ids, dtype=torch.bool)
        if mask.shape != ids.shape or mask.dtype != torch.bool or mask.device != ids.device:
            raise ValueError("invalid Boolean observation mask")
        if ((ids[mask] < 0) | (ids[mask] >= 256)).any():
            raise ValueError("observed byte id outside [0,256)")
        # Stable compaction: GRU processing trailing padding cannot change
        # the logits of earlier valid observations, including all-empty rows.
        pos = (mask.long().cumsum(1) - 1).clamp_min(0)
        rows, cols = mask.nonzero(as_tuple=True)
        packed = torch.zeros_like(ids)
        packed[rows, pos[rows, cols]] = ids[rows, cols]
        valid = torch.arange(ids.shape[1], device=ids.device)[None] < mask.sum(1, keepdim=True)
        x, _ = self.recurrent(self.embedding(packed))
        if self.memory:
            y = self.context(x, valid)
        else:
            y, _ = self.context(x)
        logits = self.decoder(self.norm(x + y))
        out = logits.new_zeros(logits.shape)
        out[rows, cols] = logits[rows, pos[rows, cols]]
        return out

    def advance(self, ids, state=None, mask=None):
        """Consume another raw-byte chunk without discarding observed history."""
        from .sequence_stream import advance

        return advance(self, ids, state, mask)
