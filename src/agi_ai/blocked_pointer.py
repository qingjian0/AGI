"""Exact blocked prefix-copy computation with optional activation recomputation."""
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def _mix(q, k, gate, gen, ids, start, width):
    length = q.shape[1]
    columns = torch.arange(k.shape[1], device=q.device)
    rows = start + torch.arange(length, device=q.device)
    score = q.bmm(k.transpose(1, 2)) / width**.5
    weights = score.masked_fill(columns[None, :] > rows[:, None], -torch.inf).softmax(-1)
    pointer = weights.new_zeros(q.shape[0], length, 256).scatter_add(
        2, ids[:, None, :].expand(-1, length, -1), weights)
    return torch.logaddexp(F.logsigmoid(-gate) + gen.log_softmax(-1),
                           F.logsigmoid(gate) + pointer.clamp_min(
                               max(1e-30, torch.finfo(pointer.dtype).tiny)).log())


def blocked_mix(query, key, gate, gen, ids, width, *, block_size, recompute=False):
    """Same full causal prefix, without a full quadratic attention activation.

    Recompute only the block mixing operation, not the recurrent base or
    projections. No detached states or truncated prefix; full gradients.
    """
    if type(block_size) is not int or block_size < 1:
        raise ValueError("positive pointer block size required")
    outputs = []
    for start in range(0, query.shape[1], block_size):
        end = min(start + block_size, query.shape[1])
        args = (query[:, start:end], key[:, :end], gate[:, start:end],
                gen[:, start:end], ids[:, :end], start, width)
        if recompute and torch.is_grad_enabled():
            outputs.append(checkpoint(_mix, *args, use_reentrant=False))
        else:
            outputs.append(_mix(*args))
    return torch.cat(outputs, dim=1)
