"""ASC-16: fixed-lag pose smoothing and retrospective visit attribution."""
from collections import Counter, defaultdict, deque

from agi_ai.asc_inference import Active
from agi_ai.asc_particles import adjacent


class Smoother(Active):
    def __init__(self, *args, lag=4, **kwargs):
        super().__init__(*args, **kwargs)
        if lag < 1:
            raise ValueError("lag must be positive")
        self.history = deque(maxlen=lag)

    def backward(self, action):
        incoming = defaultdict(Counter)
        for p, grid, w in self.pool:
            q = adjacent(p, action)
            f = grid.get(q, self.prior(q))
            if f and q != self.goal:
                incoming[q][p] += w*f
            if f < 1:
                incoming[p][p] += w*(1-f)
        return {q: {p: w/row.total() for p, w in row.items()}
                for q, row in incoming.items() if row.total()}

    def update(self, reading, action=None):
        before = self.restarts
        if action is not None:
            mass = self.positions()
            self.history.append([self.backward(action), action, max(mass, key=mass.get)])
        super().update(reading, action)
        if action is None or self.restarts != before:
            self.history.clear()

    def retrospect(self):
        """Yield historical marginals newest first, without altering the filter."""
        mass = self.positions()
        for kernel, _, _ in reversed(self.history):
            earlier = Counter()
            for q, prob in mass.items():
                for p, weight in kernel[q].items():
                    earlier[p] += prob*weight
            yield earlier
            mass = earlier


class Temporal(Smoother):
    def choose(self):
        for entry, mass in zip(reversed(self.history), self.retrospect()):
            _, action, old = entry
            revised = max(mass, key=mass.get)
            if old != revised:
                self.visits[old, action] -= 1
                self.visits[revised, action] += 1
                entry[2] = revised
        return super().choose()
