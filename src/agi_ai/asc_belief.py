"""ASC-13: Bayesian localization and mapping over finite grid hypotheses."""
from collections import Counter, deque
from itertools import product

from agi_ai.asc_world import MOVES, predict


class Belief:
    def __init__(self, known, unknown, goal, noise):
        known, unknown = frozenset(known), tuple(unknown)
        if not 0 <= noise < .5 or goal not in known or known.intersection(unknown):
            raise ValueError("invalid map or noise")
        if len(set(unknown)) != len(unknown) or len(unknown) > 8:
            raise ValueError("expected up to eight distinct uncertain cells")
        self.goal, self.maps = goal, []
        self.next, self.dist, self.sensor, self.mass = {}, {}, {}, {}
        for i, bits in enumerate(product((False, True), repeat=len(unknown))):
            cells = known.union(p for p, bit in zip(unknown, bits) if bit)
            self.maps.append(cells)
            queue = deque([goal])
            self.dist[i, goal] = 0
            while queue:
                p = queue.popleft()
                state = i, p
                dests = [(i, predict(cells, p, a, MOVES)) for a in range(4)]
                self.next[state] = dests
                self.sensor[state] = sum(1 << a for a, d in enumerate(dests) if d != state)
                for d in dests:
                    if d not in self.dist:
                        self.dist[d] = self.dist[state]+1
                        queue.append(d[1])
            self.mass.update({(i, p): 1 for p in sorted(cells) if p != goal and (i, p) in self.dist})
        if not self.mass:
            raise ValueError("no reachable non-goal starts")
        self.attempts = Counter()
        self.weights = [noise**k * (1-noise)**(4-k) for k in range(5)]

    def update(self, reading, action=None):
        """Condition on a four-bit sensor and the episode still running."""
        posterior = Counter()
        for s, w in self.mass.items():
            d = s if action is None else self.next[s][action]
            if d[1] != self.goal:
                posterior[d] += w*self.weights[(self.sensor[d]^reading).bit_count()]
        total = sum(posterior.values())
        if not total:
            raise ValueError("observation contradicts every hypothesis")
        self.mass = {s: w/total for s, w in posterior.items() if w}

    def marginal(self, index):
        result = Counter()
        for s, w in self.mass.items():
            result[s[index]] += w
        return result

    def choose(self, exploration=2.0, repeat_cost=1.0):
        signature = tuple(sorted((s, round(w, 5)) for s, w in self.mass.items() if w >= 1e-5))
        def score(a):
            cost, groups = 0., Counter()
            for s, w in self.mass.items():
                d = self.next[s][a]
                cost += w*self.dist[d]
                if d[1] != self.goal:
                    groups[self.sensor[d]] += w
            # Prefer separated predicted observations when progress is similar.
            return (cost + exploration*sum(w*w for w in groups.values())
                    + repeat_cost*self.attempts[signature, a])
        action = min(range(4), key=score)
        self.attempts[signature, action] += 1
        return action
