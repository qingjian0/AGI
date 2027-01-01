"""Opt-in composition using Core's existing differentiable memory and reader."""

import torch
from torch.nn import functional as F

from agi_ai.core import Core


def relation_logits(model: Core, records, query, depth):
    """No new parameters, target hints or state matrices."""
    return model.lookup(model.encode(records), query, depth)


def relation_loss(model, records, query, target, depth):
    return F.cross_entropy(relation_logits(model, records, query, depth), target)


def direct_relation(records, query, depth):
    """Exact latest-value table for the fully observed benchmark."""
    table = torch.zeros(len(records), 256, dtype=torch.long, device=records.device)
    for key, value in zip(records[:, :, 0].T, records[:, :, 1].T, strict=True):
        table.scatter_(1, key[:, None], value[:, None])
    for _ in range(depth):
        query = table.gather(1, query[:, None])[:, 0]
    return query
