"""ASC-19: belief-weighted skill selection and interruption."""
from collections import Counter
from math import prod

from agi_ai.asc_particles import adjacent
from agi_ai.asc_temporal import Temporal


class Risk(Temporal):
    def __init__(self, *args, skills, threshold=.65, **kwargs):
        super().__init__(*args, **kwargs)
        self.skills = skills
        self.threshold = threshold
        self.pending = ()
        self.stats = Counter()

    def clearance(self, offsets):
        total = 0.
        for (x,y), grid, w in self.pool:
            points = ((x+i,y+j) for i,j in offsets)
            total += w*prod(grid.get(p, self.prior(p)) for p in points)
        return total

    def choose(self):
        preferred = super().choose()
        mass = self.positions()
        p = max(mass, key=mass.get)
        if self.pending:
            q = adjacent((0,0), self.pending[0])
            if self.clearance([q]) < self.threshold:
                self.pending = ()
                self.stats["interrupts"] += 1
        if not self.pending:
            distance = lambda x,y: abs(x-self.goal[0])+abs(y-self.goal[1])
            options = []
            for skill in self.skills:
                if skill.actions[0] != preferred or len(skill.actions) < 2:
                    continue
                end = (p[0]+skill.delta[0], p[1]+skill.delta[1])
                if distance(*p)-distance(*end) != len(skill.actions):
                    continue
                safe = self.clearance(skill.required)
                if safe >= self.threshold:
                    options.append((safe*len(skill.actions), skill.actions))
            if options:
                self.pending = max(options)[1]
                self.stats["starts"] += 1
        if not self.pending:
            return preferred
        a, self.pending = self.pending[0], self.pending[1:]
        self.visits[p, preferred] -= 1
        self.visits[p, a] += 1
        self.stats["skill_steps"] += 1
        return a
