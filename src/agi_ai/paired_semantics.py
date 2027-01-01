"""Order-sensitive byte encoder for matched program-behavior tests."""

import torch
from torch import nn


class PairedBehavior(nn.Module):
    """Same parameters for order-preserving and multiset-only arms."""

    def __init__(self, ordered=True, width=24):
        super().__init__()
        self.ordered = ordered
        self.embedding = nn.Embedding(129, width, padding_idx=128)
        self.convs = nn.ModuleList(
            nn.Conv1d(width, width, 3, dilation=d, padding=d) for d in (1, 2, 4, 8, 16)
        )
        self.norms = nn.ModuleList(nn.GroupNorm(1, width) for _ in self.convs)
        self.head = nn.Sequential(nn.Linear(4 * width, 48), nn.GELU(), nn.Linear(48, 1))

    def forward(self, ids):
        if not self.ordered:
            ids = ids.sort(dim=1).values
        x = self.embedding(ids).transpose(1, 2)
        for layer, norm in zip(self.convs, self.norms, strict=True):
            x = x + torch.nn.functional.gelu(norm(layer(x)))
        return self.head(torch.nn.functional.adaptive_avg_pool1d(x, 4).flatten(1)).flatten()
