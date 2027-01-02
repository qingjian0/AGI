"""ASC-18: identify translation-invariant skill contracts by intervention."""
from heapq import heappop, heappush
from dataclasses import dataclass


@dataclass(frozen=True)
class Contract:
    actions: tuple
    required: frozenset
    delta: tuple

    def missing(self, origin, free):
        x, y = origin
        return {(x+i, y+j) for i, j in self.required} - free


def identify(actions, experiment):
    """Experiment returns displacement or None on any collision."""
    delta = experiment(actions, set())
    if delta is None:
        raise ValueError("skill failed in empty arena")
    n = len(actions)
    offsets = ((x, y) for x in range(-n, n+1) for y in range(-n, n+1)
               if 0 < abs(x)+abs(y) <= n)
    required = frozenset(q for q in offsets if experiment(actions, {q}) != delta)
    return Contract(tuple(actions), required, delta)


def regress(start, goal, free, contracts, shortest=False):
    """Backward search minimizing calls, optionally prioritizing steps."""
    if start not in free or goal not in free:
        return None
    queue = [(0, 0, goal)]
    best = {goal: (0, 0)}
    paths = {goal: ()}
    while queue:
        distance, calls, point = heappop(queue)
        if best[point] != (distance, calls):
            continue
        if point == start:
            return paths[point]
        for skill in contracts:
            dx, dy = skill.delta
            prev = (point[0]-dx, point[1]-dy)
            cost = (distance + (len(skill.actions) if shortest else 0), calls+1)
            if prev not in free or (prev in best and best[prev] <= cost):
                continue
            if not skill.missing(prev, free):
                best[prev] = cost
                paths[prev] = (skill,)+paths[point]
                heappush(queue, (*cost, prev))
    return None
