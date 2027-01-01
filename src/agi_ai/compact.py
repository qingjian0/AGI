"""Exact frozen suffix index using one sorted record per training window."""

from bisect import bisect_left
from collections import Counter

from agi_ai.unified import SuffixMemory


class CompactMemory(SuffixMemory):
    """Reverse contexts so every suffix occupies a contiguous range.

    Cache zero- and one-byte counts. Longer contexts are read on demand.
    """

    def __init__(self, windows, *, cache=True):
        def encode(w):
            if not isinstance(w, bytes) or len(w) != 9:
                raise ValueError("expected nine bytes")
            return w[7::-1] + w[8:]

        self.records = b"".join(sorted(encode(w) for w in windows))
        if not self.records:
            raise ValueError("empty memory")
        self.short = {}
        if not cache:
            return
        for key in [b"", *(bytes([x]) for x in set(self.records[::9]))]:
            self.short[key] = self.get(key)

    @property
    def counts(self):
        return self

    def __len__(self):
        return len(self.records) // 9

    def __getitem__(self, i):
        if not 0 <= i < len(self):
            raise IndexError(i)
        return self.records[9 * i : 9 * i + 9]

    def get(self, key):
        if key in self.short:
            return self.short[key]
        if len(key) > 8:
            return None
        prefix = key[::-1]
        lo = bisect_left(self, prefix)
        hi = bisect_left(self, prefix + b"\xff" * (10 - len(prefix)), lo)
        return Counter(self.records[lo * 9 + 8 : hi * 9 : 9]) if hi > lo else None
