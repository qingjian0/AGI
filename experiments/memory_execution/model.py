"""Adaptive latent reads over a shared causal byte representation."""
import torch
from torch import nn
from torch.nn import functional as F


class ExecutionMemory(nn.Module):
    """A tied, learned transition; repeated reads can depend on earlier reads.

    Fixed-query control retains the same parameters, read/update count and
    byte history. Neither path receives program structure or oracle states.
    """

    def __init__(self, width=32, hops=3, adaptive=True):
        super().__init__()
        self.width = width
        self.hops = hops
        self.adaptive = adaptive
        self.embedding = nn.Embedding(256, width)
        self.encoder = nn.GRU(width, width, batch_first=True)
        self.keys = nn.Linear(width, width)
        self.values = nn.Linear(width, width)
        self.query = nn.Linear(width, width)
        self.hop = nn.Parameter(torch.zeros(hops, width))
        self.transition = nn.GRUCell(width, width)
        self.norm = nn.LayerNorm(width)
        self.decoder = nn.Linear(width, 256)

    def forward(self, ids, mask=None):
        if mask is None:
            mask = torch.ones_like(ids, dtype=torch.bool)
        if ids.ndim != 2 or ids.dtype != torch.long or not ids.numel():
            raise ValueError("nonempty long byte matrix required")
        if mask.shape != ids.shape or mask.dtype != torch.bool or mask.device != ids.device:
            raise ValueError("invalid observation mask")
        if ((ids[mask] < 0) | (ids[mask] >= 256)).any():
            raise ValueError("observed byte outside vocabulary")
        pos = (mask.long().cumsum(1) - 1).clamp_min(0)
        rows, cols = mask.nonzero(as_tuple=True)
        packed = torch.zeros_like(ids)
        packed[rows, pos[rows, cols]] = ids[rows, cols]
        origin, _ = self.encoder(self.embedding(packed))
        k = self.keys(origin).unsqueeze(1)
        v = self.values(origin).unsqueeze(1)
        state = origin
        for i in range(self.hops):
            q = self.query(state if self.adaptive else origin) + self.hop[i]
            read = F.scaled_dot_product_attention(
                q.unsqueeze(1), k, v, is_causal=True,
            ).squeeze(1)
            state = self.transition(
                read.reshape(-1, self.width), state.reshape(-1, self.width),
            ).reshape_as(origin)
        logits = self.decoder(self.norm(origin + state))
        out = logits.new_zeros(logits.shape)
        out[rows, cols] = logits[rows, pos[rows, cols]]
        return out
