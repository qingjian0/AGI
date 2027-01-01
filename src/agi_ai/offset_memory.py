"""Pack overlapping nine-byte observations and index by reversed suffix."""

from array import array
from bisect import bisect_left
from collections import Counter

from agi_ai.unified import SuffixMemory


class OffsetMemory(SuffixMemory):
    def __init__(self, windows, min_support=1):
        if type(min_support) is not int or min_support < 1:
            raise ValueError("positive integer support required")
        data = bytearray()
        positions = []
        for w in windows:
            if not isinstance(w, bytes) or len(w) != 9:
                raise ValueError("expected nine bytes")
            if data.endswith(w[:8]):
                data.append(w[8])
            else:
                data.extend(w)
            positions.append(len(data) - 9)
        if not positions:
            raise ValueError("empty memory")
        self.data = bytes(data)
        self.min_support = min_support
        dtype = "H" if positions[-1] < 65536 else "I" if positions[-1] < 2**32 else "Q"
        self.offsets = array(dtype, sorted(positions, key=lambda i: self.data[i : i + 8][::-1]))
        self.short = {}
        for key in [b"", *(bytes([x]) for x in {data[i + 7] for i in positions})]:
            self.short[key] = self.get(key)

        # A rare pair cannot have a more frequent longer continuation.
        # Its zero- and one-byte contributions are already cached.
        if min_support > 1:
            pairs = Counter(self.data[i + 6 : i + 8] for i in positions)
            self.offsets = array(
                dtype, [i for i in self.offsets if pairs[self.data[i + 6 : i + 8]] >= min_support]
            )

    @property
    def counts(self):
        return self

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, i):
        pos = self.offsets[i]
        return self.data[pos : pos + 8][::-1]

    def get(self, key):
        if key in self.short:
            return self.short[key]
        if len(key) > 8:
            return None
        prefix = key[::-1]
        lo = bisect_left(self, prefix)
        hi = bisect_left(self, prefix + b"\xff" * (9 - len(key)), lo)
        if key and hi - lo < self.min_support:
            return None
        return Counter(self.data[i + 8] for i in self.offsets[lo:hi])
