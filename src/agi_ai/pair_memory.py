"""Differentiable attention over retained symbol pairs."""
import torch
from torch.nn import functional as F


def read_pairs(embedding, pairs, query, value_count, temperature=24.0, *, latest_only=False):
    """Return a distribution over values for each query.

    embedding contains normalized key vectors. pairs has shape [batch, n, 2]
    and query contains vectors shaped [batch, width]. All retained pairs
    participate in the read unless latest_only masks older writes to the same
    key. Repeated values accumulate attention mass.
    """
    if pairs.ndim != 3 or pairs.size(-1) != 2 or pairs.size(1) == 0:
        raise ValueError("nonempty symbol pairs shaped [batch, time, 2] required")
    if query.shape != (len(pairs), embedding.size(1)):
        raise ValueError("query shape must match the batch and embedding width")
    if value_count < 1 or temperature <= 0:
        raise ValueError("positive value count and temperature required")
    keys = F.embedding(pairs[..., 0], embedding)
    scores = (keys * query[:, None, :]).sum(-1) * temperature
    if latest_only:
        keys_id = pairs[..., 0]
        positions = torch.arange(pairs.size(1), device=pairs.device).expand_as(keys_id)
        last = torch.full((len(pairs), len(embedding)), -1, device=pairs.device,
                          dtype=torch.long)
        last.scatter_reduce_(1, keys_id, positions, reduce="amax", include_self=True)
        scores = scores.masked_fill(positions != last.gather(1, keys_id), float("-inf"))
    weights = scores.softmax(-1)
    result = weights.new_zeros(len(pairs), value_count)
    return result.scatter_add(1, pairs[..., 1], weights)


def lookup_latest(pairs, query_ids, missing=-1):
    """Look up the last observed value for each discrete key.

    Returns values and a Boolean found mask. Missing keys receive the
    supplied sentinel. This exact operation is a structural reference.
    """
    if pairs.ndim != 3 or pairs.size(-1) != 2 or query_ids.shape != (len(pairs),):
        raise ValueError("expected pairs [batch, time, 2] and queries [batch]")
    if pairs.size(1) == 0:
        return torch.full_like(query_ids, missing), torch.zeros_like(query_ids, dtype=torch.bool)
    positions = torch.arange(pairs.size(1), device=pairs.device).expand(len(pairs), -1)
    indices = torch.where(pairs[..., 0] == query_ids[:, None], positions, -1).amax(1)
    found = indices >= 0
    values = pairs[torch.arange(len(pairs), device=pairs.device), indices.clamp_min(0), 1]
    return torch.where(found, values, missing), found
