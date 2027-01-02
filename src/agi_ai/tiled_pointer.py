"""Exact ragged-prefix pointer reduction over query and key tiles.

Only real prefix keys contribute to the partition function. Recomputing
the reduction saves activations, not recurrent computation or state.
"""
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def _masked_mix(query, key, gate, gen, ids, left, start, largest, width, tile):
    rows = largest + start + torch.arange(query.shape[1], device=query.device)
    if tile is None:
        columns = torch.arange(key.shape[1], device=query.device)
        valid = ((columns[None, None, :] >= left[:, None, None])
                 & (columns[None, None, :] <= rows[None, :, None]))
        score = query.bmm(key.transpose(1, 2)) / width**.5
        weights = score.masked_fill(~valid, -torch.inf).softmax(-1)
        pointer = weights.new_zeros((*query.shape[:2], 256)).scatter_add(
            2, ids[:, None, :].expand(-1, query.shape[1], -1), weights)
    else:
        # Softmax's common shift may be detached: its derivative cancels
        # because both numerator and denominator have the same scale.
        # Half precision softmax normally accumulates in FP32. Match that
        # behavior to prevent overflow of a long-prefix partition sum.
        accumulator = (torch.float32 if query.dtype in (torch.float16, torch.bfloat16)
                       else query.dtype)
        maximum = query.new_full(query.shape[:2], -torch.inf, dtype=accumulator)
        denominator = query.new_zeros(query.shape[:2], dtype=accumulator)
        numerator = query.new_zeros((*query.shape[:2], 256), dtype=accumulator)
        for offset in range(0, key.shape[1], tile):
            stop = min(offset+tile, key.shape[1])
            columns = torch.arange(offset, stop, device=query.device)
            valid = ((columns[None, None, :] >= left[:, None, None])
                     & (columns[None, None, :] <= rows[None, :, None]))
            scores = (query.bmm(key[:, offset:stop].transpose(1, 2)) / width**.5
                      ).to(accumulator).masked_fill(~valid, -torch.inf)
            maximum_next = torch.maximum(maximum, scores.detach().amax(-1))
            safe = maximum_next.masked_fill(~maximum_next.isfinite(), 0)
            scale = (maximum-safe).exp()
            weight = (scores-safe[:, :, None]).exp()
            denominator = denominator*scale + weight.sum(-1)
            # Inaccessible leading padding contributes exactly zero weight.
            numerator = (numerator*scale[:, :, None]).scatter_add(
                2, ids[:, None, offset:stop].expand(-1, query.shape[1], -1), weight)
            maximum = maximum_next
        pointer = (numerator / denominator[:, :, None]).to(query.dtype)
    return torch.logaddexp(
        F.logsigmoid(-gate) + gen.log_softmax(-1),
        F.logsigmoid(gate) + pointer.clamp_min(
            max(1e-30, torch.finfo(pointer.dtype).tiny)).log())


def grouped_blocked_mix(query, key, gate, gen, ids, left, largest, width, *,
                        block_size, recompute=False, key_tile_size=None):
    """Reduce the full observed prefix, saving only optional recomputation inputs."""
    outputs = []
    for start in range(0, query.shape[1], block_size):
        end = min(start+block_size, query.shape[1])
        # Later keys are impossible observations at every query in this block.
        right = largest+end
        args = (query[:, start:end], key[:, :right], gate[:, start:end],
                gen[:, start:end], ids[:, :right], left, start, largest, width,
                key_tile_size)
        if recompute and torch.is_grad_enabled():
            outputs.append(checkpoint(_masked_mix, *args, use_reentrant=False))
        else:
            outputs.append(_masked_mix(*args))
    return torch.cat(outputs, dim=1)
