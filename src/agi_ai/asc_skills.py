"""ASC-17: mine action chunks and execute interruptible waypoint plans."""
from collections import Counter

from agi_ai.asc_world import MOVES, rollout


def mine(traces, limit=16, max_length=6, support=3):
    """Rank by potential decisions saved, counting a trace at most once."""
    counts = Counter()
    for trace in traces:
        counts.update({tuple(trace[i:i+n]) for n in range(2, max_length+1)
                       for i in range(len(trace)-n+1)})
    ranked = sorted(counts, key=lambda s: (-counts[s]*(len(s)-1), -len(s), s))
    eligible = [s for s in ranked if counts[s] >= support]
    return {s: counts[s] for s in eligible[:limit]}


def move(p, action):
    dx, dy = MOVES[action]
    return p[0]+dx, p[1]+dy


class Controller:
    def __init__(self, bounds, skills=(), chunk=None):
        if chunk is not None and chunk < 1:
            raise ValueError("invalid chunk length")
        self.skills = sorted(skills, key=len, reverse=True)
        self.chunk = chunk
        self.possible = set(bounds)
        self.pending = ()
        self.waypoint = self.expected = self.goal = None
        self.stats = Counter()

    def direct(self, pos, goal):
        distance = abs(pos[0]-goal[0])+abs(pos[1]-goal[1])
        for skill in self.skills:
            if len(skill) != distance:
                continue
            cursor = pos
            for a in skill:
                cursor = move(cursor, a)
                if cursor not in self.possible:
                    break
            else:
                if cursor == goal:
                    return skill
        return None

    def choose(self, pos, goal, neighbors):
        for p, free in neighbors.items():
            if free:
                self.possible.add(p)
            else:
                self.possible.discard(p)
        if self.pending:
            cursor = pos
            valid = pos == self.expected and self.goal == goal
            for a in self.pending:
                cursor = move(cursor, a)
                valid &= cursor in self.possible
            if not valid:
                self.pending = ()
                self.waypoint = None
                self.stats["interrupts"] += 1
        if pos == goal:
            return None
        if not self.pending:
            path = self.direct(pos, goal) if self.chunk is not None else None
            if path:
                self.stats["direct"] += 1
            else:
                self.stats["plans"] += 1
                path = rollout(self.possible, pos, goal, MOVES)
            if not path:
                return None
            self.goal = goal
            if self.chunk is None:
                self.pending = next((s for s in self.skills if path[:len(s)] == s), path[:1])
            else:
                self.pending = path[:self.chunk]
            self.waypoint = pos
            for a in self.pending:
                self.waypoint = move(self.waypoint, a)
            self.stats["multi"] += len(self.pending) > 1
        action, self.pending = self.pending[0], self.pending[1:]
        self.expected = move(pos, action)
        return action
