"""Byte-only learned binary output prediction from small generated Python programs."""

import torch
from torch import nn


class ByteBehavior(nn.Module):
    """All bytes retained; convolutions share local filters over positions."""

    def __init__(self, width=24, ordered=True):
        super().__init__()
        self.ordered = ordered
        self.embedding = nn.Embedding(129, width, padding_idx=128)
        self.features = nn.Sequential(
            nn.Conv1d(width, width, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(width, width, 5, padding=2),
            nn.GELU(),
        )
        self.readout = nn.Sequential(
            nn.Linear(4 * width, 32), nn.GELU(), nn.Linear(32, 1)
        )

    def forward(self, ids):
        if not self.ordered:
            # Parameter-identical order-removal comparator: sort bytes within code.
            ids = ids.sort(dim=1).values
        x = self.features(self.embedding(ids).transpose(1, 2))
        x = torch.nn.functional.adaptive_avg_pool1d(x, 4).flatten(1)
        return self.readout(x).flatten()
