"""Prefix-routed writer with differentiable, bounded streaming carry."""
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from agi_ai.auto_writer import AutoWriter


@dataclass(frozen=True)
class WriterCarry:
    memory: Tensor
    total: Tensor
    count: Tensor


class CausalWriter(AutoWriter):
    """Same parameters as AutoWriter; route only on observed prefixes.

    The active memory is unchanged. Extra statistics cost 2*width floating
    values and one integer count per stream. Use encode_stream for continuation.
    """

    def encode_stream(self, pairs, additive=False, *, carry=None, write_mask=None):
        if pairs.ndim != 3 or pairs.size(-1) != 2 or pairs.dtype != torch.long:
            raise ValueError("expected long pairs [batch,time,2]")
        if write_mask is None:
            write_mask = torch.ones(pairs.shape[:2], dtype=torch.bool, device=pairs.device)
        elif (write_mask.shape != pairs.shape[:2] or write_mask.dtype != torch.bool
              or write_mask.device != pairs.device):
            raise ValueError("invalid Boolean write mask")
        pairs = torch.where(write_mask[..., None], pairs, 0)
        e = F.normalize(self.embedding.weight, dim=-1)
        keys, vals = F.embedding(pairs, e).unbind(2)
        batch, width = pairs.size(0), e.size(1)
        if carry is None:
            memory = e.new_zeros(batch, width, width)
            total = e.new_zeros(batch, 2 * width)
            count = torch.zeros(batch, 1, dtype=torch.long, device=e.device)
        else:
            memory, total, count = carry.memory, carry.total, carry.count
            for tensor, shape, dtype in ((memory, (batch, width, width), e.dtype),
                                         (total, (batch, 2 * width), e.dtype),
                                         (count, (batch, 1), torch.long)):
                if tensor.shape != shape or tensor.dtype != dtype or tensor.device != e.device:
                    raise ValueError("incompatible streaming carry")
            if (count < 0).any():
                raise ValueError("negative observation count")
        writers = [(self.write, self.score), *zip(self.extra_write, self.extra_score, strict=True)]
        logits = torch.stack([score(write(keys)) for write, score in writers], -1)
        for k, v, scores, valid in zip(keys.unbind(1), vals.unbind(1),
                                       logits.unbind(1), write_mask.unbind(1), strict=True):
            active = valid[:, None]
            total = total + torch.cat((k, v), 1) * active
            count = count + active
            probability = self.router(total / count.clamp_min(1)).softmax(-1)
            if self.gate_mode == "hard":
                probability = F.one_hot(probability.argmax(-1), 3).to(probability.dtype)
            elif self.gate_mode != "soft":
                raise ValueError("unknown gate mode")
            rate = (scores.squeeze(1) * probability).sum(-1).sigmoid()[:, None] * active
            key = k.unsqueeze(1)
            residual = v.unsqueeze(1)
            if not additive:
                residual = residual - key.bmm(memory)
            memory = memory + key.transpose(1, 2).bmm(residual * rate[:, None])
        return WriterCarry(memory, total, count)

    def encode(self, pairs, additive=False, *, write_mask=None):
        return self.encode_stream(pairs, additive, write_mask=write_mask).memory
