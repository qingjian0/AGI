"""Batched triangular block solves and associative affine reduction."""
import torch
from torch.nn import functional as F

from agi_ai.block_delta import BlockDeltaCore, block_delta


def affine_reduce(a, b):
    """Compose ordered affine maps S -> A_i S + B_i, preserving order."""
    while a.size(1) > 1:
        n = a.size(1)
        even = n - n % 2
        left, right = a[:, :even:2], a[:, 1:even:2]
        na = right @ left
        nb = right @ b[:, :even:2] + b[:, 1:even:2]
        if n % 2:
            na = torch.cat((na, a[:, -1:]), dim=1)
            nb = torch.cat((nb, b[:, -1:]), dim=1)
        a, b = na, nb
    return a[:, 0], b[:, 0]


def tree_delta(keys, values, rates, initial_state, *, block_size=32,
               group_blocks=32, additive=False):
    """Bound local batched solve size; reduce affine summaries in a tree.

    For each block L R = beta(V-K S), so S' = (I-K^T L^-1 beta K) S
    + K^T L^-1 beta V. All blocks in one group are solved in parallel.
    Tree composition is associative in real arithmetic (not bitwise FP).
    """
    if block_size < 1 or group_blocks < 1:
        raise ValueError("positive block and group sizes required")
    if keys.ndim != 3 or values.ndim != 3 or rates.shape != (*keys.shape[:2], 1):
        raise ValueError("invalid key, value or rate dimensions")
    if keys.shape[:2] != values.shape[:2] or initial_state.shape != (
        keys.size(0), keys.size(2), values.size(2)
    ):
        raise ValueError("incompatible state or values")
    if any(t.dtype != keys.dtype or t.device != keys.device
           for t in (values, rates, initial_state)):
        raise ValueError("dtype and device must match")
    if keys.size(1) <= 4 * block_size:
        return block_delta(keys, values, rates, initial_state,
                           block_size=block_size, additive=additive)
    if additive:
        return initial_state + keys.transpose(1, 2).bmm(rates * values)
    batch, length, d = keys.shape
    vdim = values.size(2)
    state = initial_state
    eye = torch.eye(d, device=keys.device, dtype=keys.dtype)
    group = block_size * group_blocks
    for start in range(0, length, group):
        k, v, r = (t[:, start:start+group] for t in (keys, values, rates))
        pad = (-k.size(1)) % block_size
        if pad:
            k, v, r = (F.pad(t, (0,0,0,pad)) for t in (k,v,r))
        k = k.reshape(batch, -1, block_size, d)
        v = v.reshape(batch, -1, block_size, vdim)
        r = r.reshape(batch, -1, block_size, 1)
        kt = k.transpose(-1,-2)
        lower = (r * (k @ kt)).tril(-1)
        sol = torch.linalg.solve_triangular(
            lower, r * torch.cat((k,v), dim=-1), upper=False, unitriangular=True)
        a = eye - kt @ sol[..., :d]
        b = kt @ sol[..., d:]
        a, b = affine_reduce(a,b)
        state = a @ state + b
    return state


class TreeDeltaCore(BlockDeltaCore):
    """Opt-in Core with exactly the same parameter names and count."""
    def __init__(self, width, block_size=32, group_blocks=32):
        super().__init__(width, block_size)
        if group_blocks < 1:
            raise ValueError("positive group size required")
        self.group_blocks = group_blocks

    def encode(self, pairs, additive=False, *, initial_state=None, write_mask=None):
        if pairs.ndim != 3 or pairs.size(-1) != 2 or pairs.dtype != torch.long:
            raise ValueError("expected long symbol pairs shaped [batch, time, 2]")
        if write_mask is not None:
            if (write_mask.shape != pairs.shape[:2] or write_mask.dtype != torch.bool
                    or write_mask.device != pairs.device):
                raise ValueError("expected a Boolean write mask shaped [batch, time]")
            pairs = torch.where(write_mask[..., None], pairs, 0)
        e = F.normalize(self.embedding.weight, dim=-1)
        keys, values = F.embedding(pairs, e).unbind(2)
        rates = self.score(self.write(keys)).sigmoid()
        if write_mask is not None:
            rates = rates * write_mask[..., None]
        state = (e.new_zeros(len(pairs), e.size(1), e.size(1))
                 if initial_state is None else initial_state)
        return tree_delta(keys, values, rates, state, block_size=self.block_size,
                          group_blocks=self.group_blocks, additive=additive)
