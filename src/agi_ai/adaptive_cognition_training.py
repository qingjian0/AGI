"""Shared causal byte learner with a learned copy distribution.

No operator parser, output-position selector, task ID, or external knowledge.
The pointer maps contextual query-key scores over the observed prefix into a
distribution over the raw byte vocabulary. It can learn to copy, not execute.
"""
import torch
from torch import nn
from torch.nn import functional as F

from .unified_sequence import UnifiedSequence


class CopySequence(nn.Module):
    """Input-dependent convex mixture of shared byte decoder and prefix pointer."""

    def __init__(self, width=30):
        super().__init__()
        self.base = UnifiedSequence(width=width, memory=True)
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.copy_gate = nn.Linear(width, 1)
        self.width = width

    def forward(self, ids, mask=None, *, disable_copy=False, pointer_block_size=None, recompute_pointer=False):
        if mask is None:
            mask = torch.ones_like(ids, dtype=torch.bool)
        states = []
        hook = self.base.norm.register_forward_hook(lambda mod, args, out: states.append(out))
        try:
            base = self.base(ids, mask=mask)
        finally:
            hook.remove()
        if disable_copy:
            return base
        state, = states
        # The base compacts observed bytes. Pointer states and keys use the
        # same compact positions, including arbitrary masked holes.
        pos = (mask.long().cumsum(1) - 1).clamp_min(0)
        rows, cols = mask.nonzero(as_tuple=True)
        packed = torch.zeros_like(ids)
        packed[rows, pos[rows, cols]] = ids[rows, cols]
        if recompute_pointer and pointer_block_size is None:
            raise ValueError("pointer recomputation requires a block size")
        if pointer_block_size is not None:
            from .blocked_pointer import blocked_mix

            gen = base.new_zeros(base.shape)
            gen[rows, pos[rows, cols]] = base[rows, cols]
            combined = blocked_mix(
                self.query(state), self.key(state), self.copy_gate(state),
                gen, packed, self.width, block_size=pointer_block_size,
                recompute=recompute_pointer)
            out = base.new_zeros(base.shape)
            out[rows, cols] = combined[rows, pos[rows, cols]]
            return out
        n = ids.shape[1]
        score = self.query(state).bmm(self.key(state).transpose(1, 2)) / self.width**.5
        causal = torch.ones(n, n, dtype=torch.bool, device=ids.device).tril()
        weights = score.masked_fill(~causal, -torch.inf).softmax(-1)
        # A valid query's causal prefix contains only true observations.
        # Trailing invalid queries are discarded at the output.
        pointer = weights.new_zeros((*ids.shape, 256)).scatter_add(
            2, packed[:, None, :].expand(-1, n, -1), weights)
        gate = self.copy_gate(state)
        gen = base.new_zeros(base.shape)
        gen[rows, pos[rows, cols]] = base[rows, cols]
        combined = torch.logaddexp(F.logsigmoid(-gate) + gen.log_softmax(-1),
                                   F.logsigmoid(gate) + pointer.clamp_min(max(1e-30, torch.finfo(pointer.dtype).tiny)).log())
        out = base.new_zeros(base.shape)
        out[rows, cols] = combined[rows, pos[rows, cols]]
        return out

    @property
    def embedding(self):
        """Expose the shared byte embedding to the causal session interface."""
        return self.base.embedding

    def advance(self, ids, state=None, mask=None, *, grouped=False,
                pointer_block_size=None, recompute_pointer=False, key_tile_size=None):
        """Carry exact prefix-copy history across chunks, without reference bytes.

        grouped=True batches equal current observation lengths while preserving
        distinct unbounded histories. Optional exact query blocking and key tiling
        reduce pointer activation size; recomputation preserves gradients.
        The original row path remains default.
        """
        from .copy_stream import advance

        return advance(self, ids, state, mask, grouped=grouped,
                       pointer_block_size=pointer_block_size,
                       recompute_pointer=recompute_pointer, key_tile_size=key_tile_size)
