"""Optional fixed-capacity contextual byte counts, not neural semantics.

Set-associative context tags avoid false aliases. A Misra-Gries update keeps
bounded approximate counts of successor bytes for each context. Interpolated
shorter context probabilities handle genuine misses and discarded mass.
"""
from array import array
from math import log2

ORDERS = (1, 2, 4)


def context_code(history, order):
    if order < 1 or order > 4 or len(history) < order:
        raise ValueError("invalid context")
    return (1 << (8 * order)) | int.from_bytes(history[-order:], "little")


class ContextCounts:
    def __init__(self, buckets=256, ways=2, slots=8):
        if any(type(v) is not int or v < 1 for v in (buckets, ways, slots)):
            raise ValueError("positive integer capacities required")
        if slots > 256:
            raise ValueError("at most 256 values per row")
        self.buckets, self.ways, self.slots = buckets, ways, slots
        n = buckets * ways
        self.keys = array("Q", [0]) * n
        self.age = array("Q", [0]) * n
        self.values = bytearray(n * slots)
        self.counts = array("H", [0]) * (n * slots)
        self.clock = 0
        self.evictions = 0
        self.decrements = 0

    def _bucket(self, key):
        # Mix upper context bytes; Python int multiplication is bounded here.
        key ^= key >> 16
        key *= 0x45D9F3B
        key ^= key >> 16
        return (key % self.buckets) * self.ways

    def _find(self, key):
        start = self._bucket(key)
        for row in range(start, start + self.ways):
            if self.keys[row] == key:
                return row
        return -1

    def probability(self, key, value, prior, alpha=2.):
        row = self._find(key)
        if row < 0:
            return prior
        off = row * self.slots
        count = total = 0
        for i in range(off, off + self.slots):
            n = self.counts[i]
            total += n
            if n and self.values[i] == value:
                count = n
        return (count + alpha * prior) / (total + alpha)

    def write(self, key, value):
        if type(key) is not int or not 1 <= key < 2**64:
            raise ValueError("invalid key")
        if type(value) is not int or not 0 <= value < 256:
            raise ValueError("invalid byte")
        row = self._find(key)
        if row < 0:
            start = self._bucket(key)
            row = min(range(start, start + self.ways), key=self.age.__getitem__)
            if self.keys[row]:
                self.evictions += 1
            self.keys[row] = key
            off = row * self.slots
            for i in range(off, off + self.slots):
                self.counts[i] = 0
        self.clock += 1
        if self.clock == 2**64:
            # Rebase at overflow, maintaining relative write recency.
            order = sorted(range(len(self.age)), key=self.age.__getitem__)
            for rank, idx in enumerate(order):
                self.age[idx] = rank if self.keys[idx] else 0
            self.clock = len(self.age) + 1
        self.age[row] = self.clock
        start = row * self.slots
        free = -1
        for i in range(start, start + self.slots):
            if self.counts[i] and self.values[i] == value:
                if self.counts[i] == 65535:
                    for j in range(start, start + self.slots):
                        self.counts[j] //= 2
                self.counts[i] += 1
                return
            if not self.counts[i]:
                free = i
        if free >= 0:
            self.values[free], self.counts[free] = value, 1
        else:
            self.decrements += 1
            for i in range(start, start + self.slots):
                self.counts[i] -= 1

    @property
    def payload_bytes(self):
        return (len(self.keys)*self.keys.itemsize + len(self.age)*self.age.itemsize
                + len(self.values) + len(self.counts)*self.counts.itemsize)


class ContextPredictor:
    """Orders 1/2/4 share one fixed table; predict before optional update."""
    def __init__(self, table):
        self.table = table
        self.unigram = array("I", [0]) * 256
        self.total = 0

    def probability(self, history, value):
        p = (self.unigram[value] + 0.5) / (self.total + 128)
        for order in ORDERS:
            if len(history) >= order:
                p = self.table.probability(context_code(history, order), value, p)
        return p

    def observe(self, history, value):
        if self.unigram[value] == 2**32 - 1:
            for i in range(256):
                self.unigram[i] //= 2
            self.total = sum(self.unigram)
        self.unigram[value] += 1
        self.total += 1
        for order in ORDERS:
            if len(history) >= order:
                self.table.write(context_code(history, order), value)

    def process(self, data, *, update=True, score=True):
        history = b""
        loss = 0.
        for value in data:
            if score:
                loss -= log2(self.probability(history, value))
            if update:
                self.observe(history, value)
            history = (history + bytes((value,)))[-4:]
        return loss / len(data) if data and score else None


class PartitionedCounts:
    """Static per-order quotas prevent long contexts evicting short contexts."""
    def __init__(self, rows, slots=8):
        if type(rows) is not int or rows < 8 or rows % 8:
            raise ValueError("multiple of eight rows required")
        self.tables = {
            1: ContextCounts(rows//8, 2, slots),
            2: ContextCounts(rows//8, 2, slots),
            4: ContextCounts(rows//4, 2, slots),
        }

    @staticmethod
    def _order(key):
        return (key.bit_length()-1)//8

    def probability(self, key, value, prior, alpha=2.):
        return self.tables[self._order(key)].probability(key, value, prior, alpha)

    def write(self, key, value):
        self.tables[self._order(key)].write(key, value)

    @property
    def payload_bytes(self):
        return sum(table.payload_bytes for table in self.tables.values())

    @property
    def evictions(self):
        return sum(table.evictions for table in self.tables.values())

    @property
    def decrements(self):
        return sum(table.decrements for table in self.tables.values())


class HybridCounts:
    """Exact dense bigram counts plus bounded higher-order sparse rows."""
    def __init__(self, higher_rows=1024):
        if type(higher_rows) is not int or higher_rows < 2 or higher_rows % 2:
            raise ValueError("even higher-order capacity required")
        self.short = array("H", [0]) * (256 * 256)
        self.totals = array("I", [0]) * 256
        self.higher = ContextCounts(higher_rows//2, 2, 8)

    def probability(self, key, value, prior, alpha=2.):
        if 256 <= key < 512:
            row = key-256
            return (self.short[row*256+value]+alpha*prior)/(self.totals[row]+alpha)
        return self.higher.probability(key, value, prior, alpha)

    def write(self, key, value):
        if 256 <= key < 512:
            row = key-256
            i = row*256 + value
            if self.short[i] == 65535:
                for j in range(row*256, (row+1)*256):
                    self.short[j] //= 2
                self.totals[row] = sum(self.short[row*256:(row+1)*256])
            self.short[i] += 1
            self.totals[row] += 1
        else:
            self.higher.write(key, value)

    @property
    def payload_bytes(self):
        return (len(self.short)*self.short.itemsize + len(self.totals)*self.totals.itemsize
                + self.higher.payload_bytes)

    @property
    def evictions(self):
        return self.higher.evictions

    @property
    def decrements(self):
        return self.higher.decrements
