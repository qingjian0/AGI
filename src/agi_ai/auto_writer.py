"""Optional input-conditioned routing for Core write gates."""

import torch
from torch import nn
from torch.nn import functional as F

from agi_ai.writer_core import WriterCore


class AutoWriter(WriterCore):
    def __init__(self, width):
        super().__init__(width, "task")
        self.router = nn.Sequential(nn.Linear(2 * width, 32), nn.GELU(), nn.Linear(32, 3))
        self.gate_mode = "soft"

    def route(self, pairs):
        if pairs.size(1) == 0:
            raise ValueError("routing requires at least one observed pair")
        embeddings = F.embedding(pairs, F.normalize(self.embedding.weight, dim=-1))
        features = embeddings.mean(1).flatten(1)
        probabilities = self.router(features).softmax(-1)
        if self.gate_mode == "hard":
            probabilities = F.one_hot(probabilities.argmax(-1), 3).to(probabilities.dtype)
        elif self.gate_mode != "soft":
            raise ValueError("unknown gate mode")
        return probabilities

    def encode(self, pairs, additive=False, **kwargs):
        if kwargs:
            raise ValueError("carry and masks are outside this experiment")
        e = F.normalize(self.embedding.weight, dim=-1)
        keys, values = F.embedding(pairs, e).unbind(2)
        probabilities = self.route(pairs)
        writers = [(self.write, self.score), *zip(self.extra_write, self.extra_score, strict=True)]
        logits = torch.stack([score(write(keys)) for write, score in writers], dim=-1)
        rates = (logits * probabilities[:, None, None, :]).sum(-1).sigmoid()
        state = e.new_zeros(len(pairs), e.size(1), e.size(1))
        for k, v, b in zip(keys.unbind(1), values.unbind(1), rates.unbind(1), strict=True):
            k = k.unsqueeze(1)
            residual = v.unsqueeze(1)
            if not additive:
                residual = residual - k.bmm(state)
            state = state + k.transpose(1, 2).bmm(residual * b.unsqueeze(1))
        return state

