"""Persistent causal state for the same trained UnifiedSequence weights.

State can be carried across calls (including content-independent boundaries),
detached explicitly for truncated training, or reset by discarding it. It is
not a knowledge store: state is ephemeral and tied to model parameters.
"""
from dataclasses import dataclass

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class SequenceState:
    recurrent: torch.Tensor
    context: torch.Tensor

    def detach(self):
        return SequenceState(self.recurrent.detach(), self.context.detach())


def _dense(model, ids, previous):
    h = None if previous is None else previous.recurrent
    c = None if previous is None else previous.context
    x, h = model.recurrent(model.embedding(ids), h)
    if not model.memory:
        y, c = model.context(x, c)
    else:
        layer = model.context
        q, k, v = layer.qkv(x).chunk(3, -1)
        q, k, v = F.normalize(q, dim=-1), F.normalize(k, dim=-1), v.tanh()
        beta = layer.rate(x).sigmoid()
        if c is None:
            c = x.new_zeros(x.shape[0], x.shape[-1], x.shape[-1])
        reads = []
        for i in range(0, ids.shape[1], layer.block_size):
            j = i + layer.block_size
            ki, vi, qi, bi = k[:, i:j], v[:, i:j], q[:, i:j], beta[:, i:j]
            lower = (bi * ki.bmm(ki.transpose(1, 2))).tril(-1)
            residual = torch.linalg.solve_triangular(
                lower, bi * (vi - ki.bmm(c)), upper=False, unitriangular=True
            )
            reads.append(qi.bmm(c) + qi.bmm(ki.transpose(1, 2)).tril().bmm(residual))
            c = c + ki.transpose(1, 2).bmm(residual)
        read = torch.cat(reads, dim=1)
        gate = layer.gate(x).sigmoid()
        y = layer.output(gate * read + (1 - gate) * layer.transform(x).tanh())
    return model.decoder(model.norm(x + y)), SequenceState(h, c)


def advance(model, ids, previous=None, mask=None):
    """Advance the actual trained recurrent/associative state on observed bytes.

    Logits at masked positions are zero; unobserved IDs are ignored. Returned
    state contains exactly observed positions, without padding contamination.
    """
    if ids.ndim != 2 or ids.dtype != torch.long or not ids.numel():
        raise ValueError("nonempty long byte matrix required")
    if mask is None:
        mask = torch.ones_like(ids, dtype=torch.bool)
    if mask.shape != ids.shape or mask.dtype != torch.bool or mask.device != ids.device:
        raise ValueError("invalid Boolean observation mask")
    if ((ids[mask] < 0) | (ids[mask] >= 256)).any():
        raise ValueError("observed byte id outside [0,256)")
    w, batch = model.embedding.embedding_dim, ids.shape[0]
    p = model.embedding.weight
    if previous is not None:
        if not isinstance(previous, SequenceState):
            raise TypeError("invalid sequence state")
        expected = ((1, batch, w), (batch, w, w) if model.memory else (1, batch, w))
        for t, shape in zip((previous.recurrent, previous.context), expected, strict=True):
            if t.shape != shape or t.device != p.device or t.dtype != p.dtype:
                raise ValueError("incompatible sequence state")
    if mask.all():
        return _dense(model, ids, previous)
    if previous is None:
        previous = SequenceState(p.new_zeros(1, batch, w),
                                 p.new_zeros(batch, w, w) if model.memory else p.new_zeros(1, batch, w))
    outputs, hs, cs = [], [], []
    dim = 0 if model.memory else 1
    # Compact each row independently because the number of observed tokens
    # differs by row; the last true position, not padded length, determines state.
    for n in range(batch):
        active = mask[n]
        old = SequenceState(previous.recurrent[:, n:n+1], previous.context.narrow(dim, n, 1))
        row = p.new_zeros(ids.shape[1], 256)
        if active.any():
            logits, new = _dense(model, ids[n, active][None], old)
            row[active] = logits[0]
        else:
            new = old
        outputs.append(row)
        hs.append(new.recurrent)
        cs.append(new.context)
    return torch.stack(outputs), SequenceState(torch.cat(hs, 1), torch.cat(cs, dim))
