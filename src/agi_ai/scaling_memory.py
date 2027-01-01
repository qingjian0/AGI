"""Optional exact sparse latest-write index and static pointer doubling.

Only discrete nonnegative integer keys and values are supported. No learned
similarity or semantic retrieval is claimed. Missing keys are explicitly
represented by a false found mask, not guessed.
"""
from dataclasses import dataclass

import numpy as np


def _ids(x):
    x = np.asarray(x)
    if x.dtype.kind not in "iu" or np.any(x < 0) or (
        x.dtype.kind == "u" and np.any(x > np.iinfo(np.int64).max)
    ):
        raise ValueError("expected nonnegative int64-compatible IDs")
    return x.astype(np.int64, copy=False)


@dataclass(frozen=True)
class SparseLatest:
    keys: np.ndarray
    values: np.ndarray

    @classmethod
    def build(cls, keys, values):
        """Build a sorted immutable snapshot, retaining only latest writes."""
        keys, values = _ids(keys), _ids(values)
        if keys.ndim != 1 or keys.shape != values.shape:
            raise ValueError("expected equally sized 1D key/value arrays")
        order = np.argsort(keys, kind="stable")
        sk = keys[order]
        latest = np.r_[sk[:-1] != sk[1:], True] if len(sk) else np.empty(0, dtype=bool)
        k, v = sk[latest], values[order[latest]]
        k.flags.writeable = v.flags.writeable = False
        return cls(k, v)

    def update(self, keys, values):
        """New snapshot with a batch appended, older snapshot unchanged."""
        k, v = _ids(keys), _ids(values)
        if k.ndim != 1 or k.shape != v.shape:
            raise ValueError("expected equally sized 1D key/value arrays")
        return self.build(np.concatenate((self.keys, k)), np.concatenate((self.values, v)))

    def locate(self, query):
        q = _ids(query)
        pos = np.searchsorted(self.keys, q)
        if not len(self.keys):
            return np.full(q.shape, -1, dtype=np.int64)
        found = (pos < len(self.keys)) & (self.keys[np.minimum(pos, len(self.keys)-1)] == q)
        return np.where(found, pos, -1)

    def read(self, query):
        pos = self.locate(query)
        if not len(self.keys):
            return pos, pos >= 0
        return np.where(pos >= 0, self.values[np.maximum(pos, 0)], -1), pos >= 0

    @property
    def nbytes(self):
        return self.keys.nbytes + self.values.nbytes


class JumpIndex:
    """Static exact pointer powers for repeated endpoint queries.

    Intermediate values must be observed keys or longer paths fail. Endpoints
    may be unseen values, including on the very last step. Internally augment
    key IDs with terminal values, preserving that distinction.
    """

    def __init__(self, memory, max_hops):
        if type(max_hops) is not int or max_hops < 1:
            raise ValueError("positive integer hop limit required")
        self.max_hops = max_hops
        self.ids = np.union1d(memory.keys, memory.values)
        # Include a permanent missing state at the end, simplifying gathers.
        self.n = len(self.ids)
        first = np.full(self.n + 1, self.n, dtype=np.int64)
        first[np.searchsorted(self.ids, memory.keys)] = np.searchsorted(self.ids, memory.values)
        self.jumps = [first]
        for _ in range(1, max_hops.bit_length()):
            self.jumps.append(self.jumps[-1][self.jumps[-1]])

    def endpoint(self, query, hops):
        if type(hops) is not int or not 1 <= hops <= self.max_hops:
            raise ValueError("hop count out of range")
        q = _ids(query)
        if not self.n:
            return np.full(q.shape, -1, dtype=np.int64), np.zeros(q.shape, dtype=bool)
        pos = np.searchsorted(self.ids, q)
        found = (pos < self.n) & (self.ids[np.minimum(pos, self.n-1)] == q)
        pos = np.where(found, pos, self.n)
        for bit, jump in enumerate(self.jumps):
            if (hops >> bit) & 1:
                pos = jump[pos]
        found = pos < self.n
        return np.where(found, self.ids[np.minimum(pos, self.n-1)], -1), found

    @property
    def nbytes(self):
        return self.ids.nbytes + sum(j.nbytes for j in self.jumps)
