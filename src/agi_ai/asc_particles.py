"""ASC-14: bounded pose hypotheses with conditional occupancy grids."""
from bisect import bisect_left
from collections import Counter
from itertools import accumulate
from random import Random

from agi_ai.asc_world import MOVES, rollout


def adjacent(p, a):
    dx, dy = MOVES[a]
    return p[0]+dx, p[1]+dy


class Particles:
    def __init__(self, known, unknown, goal, noise, capacity, seed):
        self.known, self.unknown = set(known), set(unknown)
        if goal not in self.known or self.known & self.unknown or capacity < 1:
            raise ValueError("invalid map or capacity")
        if not 0 <= noise < .5:
            raise ValueError("invalid noise")
        self.goal, self.noise, self.capacity = goal, noise, capacity
        self.rng = Random(seed)
        self.visits = Counter()
        self.resamples = self.restarts = 0
        self.pool = self.starts()

    def starts(self):
        return [(p, {p: 1.}, self.prior(p)) for p in sorted(self.known | self.unknown)
                if p != self.goal]

    def prior(self, p):
        return .75 if p in self.unknown else float(p in self.known)

    def advance(self, action):
        for p, grid, weight in self.pool:
            if action is None:
                yield p, grid.copy(), weight
                continue
            q = adjacent(p, action)
            free = grid.get(q, self.prior(q))
            if free and q != self.goal:
                moved = grid.copy()
                moved[q] = 1.
                yield q, moved, weight*free
            if free < 1:
                blocked = grid.copy()
                blocked[q] = 0.
                yield p, blocked, weight*(1-free)

    def update(self, reading, action=None):
        candidates = []
        for p, grid, w in self.advance(action):
            for a in range(4):
                q = adjacent(p, a)
                f = grid.get(q, self.prior(q))
                likelihood = 1-self.noise if reading & (1 << a) else self.noise
                z = f*likelihood + (1-f)*(1-likelihood)
                if not z:
                    break
                w *= z
                if q in self.unknown:
                    grid[q] = f*likelihood/z
            else:
                candidates.append((p, grid, w))
        if not candidates:
            if action is None:
                raise ValueError("impossible sensor reading")
            self.restarts += 1
            self.pool = self.starts()
            return self.update(reading)
        total = sum(w for _, _, w in candidates)
        self.pool = [(p, g, w/total) for p, g, w in candidates]
        if len(self.pool) > self.capacity:
            # Systematic resampling. Shared grids are copied on the next update.
            offset = self.rng.random()
            out = []
            i, cumulative = 0, self.pool[0][2]
            for j in range(self.capacity):
                target = (j+offset)/self.capacity
                while cumulative < target and i+1 < len(self.pool):
                    i += 1
                    cumulative += self.pool[i][2]
                p, g, _ = self.pool[i]
                out.append((p, g, 1/self.capacity))
            self.pool = out
            self.resamples += 1

    def positions(self):
        mass = Counter()
        for p, _, w in self.pool:
            mass[p] += w
        return mass

    def occupancy(self, q):
        return sum(w*g.get(q, self.prior(q)) for _, g, w in self.pool)

    def choose(self):
        mass = self.positions()
        best = max(mass, key=mass.get)
        # Approximate a posterior vote with equally spaced quantiles.
        k = 4 if mass[best] > .8 else 12
        votes = Counter()
        cumulative = list(accumulate(w for _, _, w in self.pool))
        for j in range(k):
            p, grid, _ = self.pool[bisect_left(cumulative, (j+.5)/k)]
            cells = self.known | {q for q in self.unknown if grid.get(q, .75) >= .5}
            path = rollout(cells, p, self.goal, MOVES)
            if not path:
                path = rollout(self.known | self.unknown, p, self.goal, MOVES)
            if path:
                votes[path[0]] += 1
        total = sum(votes.values()) or 1.
        a = max(range(4), key=lambda i: votes[i]/total-.35*self.visits[best, i])
        self.visits[best, a] += 1
        return a
