"""Bounded replay. Only retained examples and the arriving batch are visible."""

from collections import Counter
from math import log2
from random import Random

from agi_ai.compact import CompactMemory


class ReplayMemory(CompactMemory):
    def __init__(self, windows, budget, policy="diverse", seed=0):
        rows = list(windows)
        if not rows or any(not isinstance(w, bytes) or len(w) != 9 for w in rows):
            raise ValueError("expected nine-byte records")
        if type(budget) is not int or budget < 1:
            raise ValueError("invalid budget")
        rng = Random(seed)
        rng.shuffle(rows)
        if policy == "frequency":
            counts = Counter(rows)
            rows.sort(key=counts.get, reverse=True)
        elif policy == "diverse":
            seen = Counter()

            def occurrence(w):
                seen[w] += 1
                return seen[w]

            rows.sort(key=occurrence)
        elif policy == "gain":
            # Leave one occurrence out. Reward predictable continuations
            # relative to their marginal probability, discount identical copies.
            marginal = Counter(w[-1] for w in rows)
            contexts = Counter(w[i:8] for w in rows for i in range(8))
            events = Counter(w[i:] for w in rows for i in range(8))

            def gain(w):
                prior = (marginal[w[-1]] - 0.5) / (len(rows) - 1 + 128)
                p = prior
                for i in range(7, -1, -1):
                    p = (events[w[i:]] - 1 + 2 * p) / (contexts[w[i:8]] + 1)
                return log2(p / prior)

            seen = Counter()

            def score(w):
                seen[w] += 1
                return gain(w) - 2 * log2(seen[w])

            rows.sort(key=score, reverse=True)
        elif policy != "random":
            raise ValueError("unknown retention policy")
        super().__init__(rows[:budget], cache=False)

    def replay(self):
        for i in range(len(self)):
            row = self[i]
            yield row[7::-1] + row[8:]

    def read(self, values):
        # Short counts are scratch space, never retained between batches.
        reader = CompactMemory.__new__(CompactMemory)
        reader.records = self.records
        reader.short = {}
        for key in [b"", *(bytes([x]) for x in set(self.records[::9]))]:
            reader.short[key] = reader.get(key)
        return reader.read(values)
