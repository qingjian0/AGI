"""Compile exact latest-write masks once for differentiable repeated reads."""
import math
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F


@dataclass(frozen=True)
class LatestPairs:
    keys: Tensor
    values: Tensor
    valid: Tensor
    key_count: int
    value_count: int

    @classmethod
    def compile(cls, pairs, key_count, value_count):
        """Retain last writes by dense index or stable sparse sorting."""
        if (pairs.ndim != 3 or pairs.size(-1) != 2 or pairs.dtype != torch.long
                or not pairs.size(0) or not pairs.size(1)):
            raise ValueError("nonempty long pairs [batch,time,2] required")
        if key_count < 1 or value_count < 1:
            raise ValueError("positive alphabet sizes required")
        keys, values = pairs.unbind(-1)
        if ((keys < 0) | (keys >= key_count) | (values < 0)
                | (values >= value_count)).any():
            raise ValueError("symbol outside alphabet")
        # Dense indexing is cheaper for a small alphabet. For very sparse
        # alphabets avoid allocating key_count slots per batch and sort instead.
        batch, length = keys.shape
        if key_count <= 2 * length:
            last_index = keys.new_full((batch, key_count), -1)
            positions = torch.arange(length, device=keys.device).expand_as(keys)
            last_index.scatter_reduce_(1, keys, positions, reduce="amax", include_self=True)
            present = last_index >= 0
            ranks = present.cumsum(1) - 1
            row, key = present.nonzero(as_tuple=True)
            col = ranks[row, key]
            val = values[row, last_index[row, key]]
            width = int(present.sum(1).max())
        else:
            sorted_keys, order = keys.sort(dim=1, stable=True)
            present = torch.ones_like(sorted_keys, dtype=torch.bool)
            present[:, :-1] = sorted_keys[:, :-1] != sorted_keys[:, 1:]
            ranks = present.cumsum(1) - 1
            row, pos = present.nonzero(as_tuple=True)
            col = ranks[row, pos]
            key = sorted_keys[row, pos]
            val = values[row, order[row, pos]]
            width = int(present.sum(1).max())
        compact_keys = keys.new_zeros(batch, width)
        compact_values = values.new_zeros(batch, width)
        valid = torch.zeros_like(compact_keys, dtype=torch.bool)
        compact_keys[row, col] = key
        compact_values[row, col] = val
        valid[row, col] = True
        return cls(compact_keys, compact_values, valid, key_count, value_count)

    @property
    def payload_bytes(self):
        return sum(x.numel() * x.element_size() for x in (self.keys, self.values, self.valid))

    def read(self, embedding, query, temperature=24.0):
        """Same latest-only soft distribution, for [B,W] or [B,Q,W] queries.

        Embedding is supplied afresh, preserving gradients and supporting
        parameter updates. Index compilation is discrete and not learned.
        Absent discrete keys are not certified by soft attention.
        """
        if (embedding.ndim != 2 or embedding.size(0) != self.key_count
                or query.ndim not in (2, 3) or query.size(0) != self.keys.size(0)
                or query.size(-1) != embedding.size(1)
                or not math.isfinite(temperature) or temperature <= 0):
            raise ValueError("invalid embedding, query or temperature")
        squeeze = query.ndim == 2
        if squeeze:
            query = query[:, None, :]
        keys = F.embedding(self.keys, embedding)
        scores = query.bmm(keys.transpose(1, 2)) * temperature
        weights = scores.masked_fill(~self.valid[:, None, :], float("-inf")).softmax(-1)
        result = weights.new_zeros(query.size(0), query.size(1), self.value_count)
        result = result.scatter_add(2, self.values[:, None, :].expand_as(weights), weights)
        return result[:, 0] if squeeze else result
