"""ASC-15: pose-stratified filtering and prospective localization."""
from collections import defaultdict

from agi_ai.asc_particles import Particles, adjacent


class Stratified(Particles):
    def advance(self, action):
        # Compress paths arriving at the same pose before the next observation.
        groups = defaultdict(list)
        for p, grid, w in super().advance(action):
            groups[p].append((grid, w))
        for p, paths in groups.items():
            if len(paths) == 1:
                yield p, *paths[0]
                continue
            total = sum(w for _, w in paths)
            if total <= 0:
                continue
            # Store only deviations from the independent free-cell prior.
            delta = defaultdict(float)
            for grid, w in paths:
                for q, f in grid.items():
                    if q in self.unknown:
                        delta[q] += (f-.75)*w
            merged = {q: min(1., max(0., .75+d/total)) for q, d in delta.items()}
            merged[p] = 1.
            yield p, merged, total


class Active(Stratified):
    def value(self, action):
        """Probability of arrival or correct MAP pose after the next reading."""
        maxima = [0.]*16
        remaining = 0.
        for p, grid, w in self.advance(action):
            remaining += w
            likelihood = [w]
            for a in range(4):
                q = adjacent(p, a)
                f = grid.get(q, self.prior(q))
                bit = self.noise + (1-2*self.noise)*f
                likelihood = [v*(1-bit) for v in likelihood]+[v*bit for v in likelihood]
            maxima = list(map(max, maxima, likelihood))
        return 1-remaining+sum(maxima)

    def choose(self):
        preferred = super().choose()
        mass = self.positions()
        best = max(mass, key=mass.get)
        if mass[best] > .8:
            return preferred
        self.visits[best, preferred] -= 1
        score = [self.value(a)+.12*(a == preferred)-.06*self.visits[best, a]
                 for a in range(4)]
        action = max(range(4), key=score.__getitem__)
        self.visits[best, action] += 1
        return action
