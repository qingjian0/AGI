"""Experimental matched whole/prefix/local routing comparison (not default)."""

import torch
from torch.nn import functional as F

from agi_ai.auto_writer import AutoWriter


class ModeWriter(AutoWriter):
    """Use whole, prefix, or current-pair features with identical routing weights."""

    def __init__(self, width, context="local"):
        super().__init__(width)
        if context not in ("whole", "prefix", "local"):
            raise ValueError("unknown write routing context")
        self.context = context

    def probabilities(self, pairs):
        if pairs.ndim != 3 or pairs.size(-1) != 2 or not pairs.size(1):
            raise ValueError("nonempty symbol pairs required")
        e = F.normalize(self.embedding.weight, dim=-1)
        features = F.embedding(pairs, e).flatten(2)
        if self.context == "whole":
            features = features.mean(1, keepdim=True).expand_as(features)
        elif self.context == "prefix":
            counts = torch.arange(1, pairs.size(1) + 1, device=pairs.device,
                                  dtype=features.dtype)[None, :, None]
            features = features.cumsum(1) / counts
        return self.router(features).softmax(-1)

    def encode(self, pairs, additive=False, *, initial_state=None):
        if initial_state is not None and self.context != "local":
            raise ValueError("carry is implemented only for local routing")
        e = F.normalize(self.embedding.weight, dim=-1)
        keys, values = F.embedding(pairs, e).unbind(2)
        p = self.probabilities(pairs)
        writers = [(self.write, self.score), *zip(self.extra_write, self.extra_score, strict=True)]
        logits = torch.stack([score(write(keys)) for write, score in writers], dim=-1)
        rates = (logits * p.unsqueeze(2)).sum(-1).sigmoid()
        shape = (len(pairs), e.size(1), e.size(1))
        if initial_state is None:
            state = e.new_zeros(shape)
        else:
            if (initial_state.shape != shape or initial_state.dtype != e.dtype
                    or initial_state.device != e.device):
                raise ValueError("invalid carried state")
            state = initial_state
        for k, v, b in zip(keys.unbind(1), values.unbind(1), rates.unbind(1), strict=True):
            k = k.unsqueeze(1)
            residual = v.unsqueeze(1)
            if not additive:
                residual = residual - k.bmm(state)
            state = state + k.transpose(1, 2).bmm(residual * b.unsqueeze(1))
        return state
