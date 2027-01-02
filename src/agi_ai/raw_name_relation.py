"""Opt-in raw-byte name relation scorer.

The caller supplies aligned padded names, a query and newest-first writer
history. This module does not infer variable boundaries, scope or influence.
Byte embeddings and score are trainable; equality is not a supplied feature.
"""
import torch
from torch import nn


class RawNameRelation(nn.Module):
    """Learned raw-character comparison with optional max mismatch pooling.

    The max pool preserves the strongest mismatch independently of padding or
    name length. Mean pool remains the historical training default; changing
    the pooling of frozen weights is an explicit inference ablation.
    """

    def __init__(self, aggregation: str = "mean"):
        super().__init__()
        if aggregation not in ("mean", "max"):
            raise ValueError("aggregation must be mean or max")
        self.aggregation = aggregation
        self.embed = nn.Embedding(257, 12)
        self.score = nn.Sequential(nn.Linear(25, 24), nn.Tanh(), nn.Linear(24, 1))

    def forward(self, x):
        if x.ndim != 3 or x.shape[1] < 2 or x.shape[2] < 1:
            raise ValueError("expected [batch, query+writers, bytes]")
        chars = self.embed(x)
        query = chars[:, 0:1]
        writers = chars[:, 1:]
        occupied = (x[:, 0:1] != 256) | (x[:, 1:] != 256)
        n = occupied.sum(-1, keepdim=True).clamp_min(1)
        mismatch = (query - writers).abs() * occupied[..., None]
        if self.aggregation == "max":
            dist = mismatch.amax(-2)
        else:
            dist = mismatch.sum(-2) / n
        prod = ((query * writers) * occupied[..., None]).sum(-2) / n
        age = torch.log1p(
            torch.arange(writers.shape[1], dtype=chars.dtype, device=x.device)
        ) / 3
        age = age[None, :, None].expand(len(x), -1, -1)
        return self.score(torch.cat((dist, prod, age), -1)).squeeze(-1)
