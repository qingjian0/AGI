"""Role-attentive raw-byte conditional execution with explicit structural bias."""

import torch
from torch import nn
from torch.nn import functional as F


class RawBinding(nn.Module):
    """Eight name/value roles, one operator; no parser or oracle at inference.

    A network points at role bytes. Soft associative reads match reference
    bytes to the two assignment keys. Learned comparison/parity heads and
    explicit conditional mixture execute the selected reference.
    """

    def __init__(self, width=24):
        super().__init__()
        self.embedding = nn.Embedding(129, width, padding_idx=128)
        self.context = nn.ModuleList(
            nn.Conv1d(width, width, 3, dilation=d, padding=d) for d in (1, 2, 4, 8, 16)
        )
        self.norms = nn.ModuleList(nn.GroupNorm(1, width) for _ in self.context)
        self.position = nn.Parameter(torch.randn(96, width) * .02)
        self.roles = nn.Linear(width, 9)
        self.compare = nn.Sequential(nn.Linear(3 * width, 48), nn.GELU(), nn.Linear(48, 1))
        self.parity = nn.Linear(width, 1)

    def forward(self, ids, *, return_roles=False):
        e = self.embedding(ids)
        x = (e + self.position[:ids.shape[1]]).transpose(1, 2)
        for conv, norm in zip(self.context, self.norms, strict=True):
            x = x + F.gelu(norm(conv(x)))
        scores = self.roles(x.transpose(1, 2)).transpose(1, 2)
        scores = scores.masked_fill(ids[:, None] == 128, -1e4)
        a = scores.softmax(-1)
        # Role pointer distributions over *characters*: no external parsing.
        # Relative key match uses the learned embedding with cosine similarity.
        slots = a @ e
        logits = self.execute_slots(slots)
        return (logits, scores) if return_roles else logits

    def execute_slots(self, slots):
        """Execute predicted role embeddings; external slots only for diagnosis."""
        keys = F.normalize(slots[:, [0, 2]], dim=-1)
        refs = F.normalize(slots[:, [4, 5, 7, 8]], dim=-1)
        match = (refs @ keys.transpose(1, 2) * 16).softmax(-1)
        values = slots[:, [1, 3]]
        reads = match @ values
        condition = self.compare(torch.cat((reads[:, 0], reads[:, 1], slots[:, 6]), -1))
        gate = condition.sigmoid().flatten()
        parity = self.parity(reads[:, 2:]).sigmoid().squeeze(-1)
        p = gate * parity[:, 0] + (1 - gate) * parity[:, 1]
        return torch.logit(p.clamp(1e-5, 1-1e-5))
