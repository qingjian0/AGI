"""Optional task-conditioned write gates for the shared Core memory."""

import torch
from torch import nn
from torch.nn import functional as F

from agi_ai.core import Core


class WriterCore(Core):
    def __init__(self, width, mode):
        if mode not in ("base", "pooled", "task"):
            raise ValueError("unknown writer mode")
        super().__init__(width)
        self.mode = mode
        self.task = 0
        self.extra_write = nn.ModuleList(nn.Linear(width, 5) for _ in range(2))
        self.extra_score = nn.ModuleList(nn.Linear(5, 1) for _ in range(2))

    def encode(self, pairs, additive=False, **kwargs):
        if self.mode == "base":
            return super().encode(pairs, additive, **kwargs)
        if kwargs:
            raise ValueError("carry and masks are outside this experiment")
        e = F.normalize(self.embedding.weight, dim=-1)
        keys, values = F.embedding(pairs, e).unbind(2)
        writers = [(self.write, self.score), *zip(self.extra_write, self.extra_score, strict=True)]
        if self.mode == "task":
            write, score = writers[self.task]
            rates = score(write(keys)).sigmoid()
        else:
            rates = torch.stack([score(write(keys)) for write, score in writers]).mean(0).sigmoid()
        state = e.new_zeros(len(pairs), e.size(1), e.size(1))
        for k, v, b in zip(keys.unbind(1), values.unbind(1), rates.unbind(1), strict=True):
            k = k.unsqueeze(1)
            residual = v.unsqueeze(1)
            if not additive:
                residual = residual - k.bmm(state)
            state = state + k.transpose(1, 2).bmm(residual * b.unsqueeze(1))
        return state


