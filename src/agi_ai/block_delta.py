"""Opt-in triangular block evaluation of the exact ordered delta recurrence."""
import torch
from torch.nn import functional as F

from agi_ai.core import Core


def block_delta(keys, values, rates, initial_state, *, block_size=32, additive=False):
    """Evaluate delta memory in bounded blocks using a unit triangular solve.

    Keys [B,T,D], values [B,T,V], rates [B,T,1], state [B,D,V].
    A zero rate is a masked write. For each block, solve
    R_i + beta_i sum_{j<i} (k_i @ k_j) R_j = beta_i (v_i-k_i @ S_0).
    Then S_end = S_0 + K^T R.
    """
    if block_size < 1:
        raise ValueError("positive block size required")
    if keys.ndim != 3 or values.ndim != 3 or rates.shape != (*keys.shape[:2], 1):
        raise ValueError("invalid key, value or rate dimensions")
    if keys.shape[:2] != values.shape[:2] or initial_state.shape != (
        keys.size(0), keys.size(2), values.size(2)
    ):
        raise ValueError("incompatible state or values")
    if any(t.dtype != keys.dtype or t.device != keys.device
           for t in (values, rates, initial_state)):
        raise ValueError("dtype and device must match")
    state = initial_state
    for start in range(0, keys.size(1), block_size):
        k = keys[:, start:start + block_size]
        v = values[:, start:start + block_size]
        beta = rates[:, start:start + block_size]
        if additive:
            residual = beta * v
        else:
            gram = k.bmm(k.transpose(1, 2))
            lower = (beta * gram).tril(-1)
            residual = torch.linalg.solve_triangular(
                lower, beta * (v - k.bmm(state)), upper=False, unitriangular=True
            )
        state = state + k.transpose(1, 2).bmm(residual)
    return state


class BlockDeltaCore(Core):
    """Same parameters as Core, with an explicit opt-in block encode path."""
    def __init__(self, width, block_size=32):
        super().__init__(width)
        if block_size < 1:
            raise ValueError("positive block size required")
        self.block_size = block_size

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
        return block_delta(keys, values, rates, state, block_size=self.block_size,
                           additive=additive)
