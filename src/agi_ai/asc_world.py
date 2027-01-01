"""ASC-11: infer actuator bindings and replan on a known traversable map."""
from collections import Counter, deque
from itertools import permutations

MOVES = ((1, 0), (-1, 0), (0, 1), (0, -1))
PRIOR = tuple(permutations(MOVES))


def predict(cells, state, action, model):
    dx, dy = model[action]
    dest = (state[0]+dx, state[1]+dy)
    return dest if dest in cells else state


def rollout(cells, state, goal, model):
    """Shortest simulated action sequence under a single hypothesis."""
    queue = deque([(state, ())])
    seen = {state}
    while queue:
        here, path = queue.popleft()
        if here == goal:
            return path
        for action in range(4):
            nxt = predict(cells, here, action, model)
            if nxt not in seen:
                seen.add(nxt)
                queue.append((nxt, path+(action,)))
    return None


class World:
    def __init__(self, models=PRIOR):
        self.models = tuple(models)
        if not self.models:
            raise ValueError("empty hypotheses")
        self.resets = 0

    def observe(self, cells, state, action, actual):
        def consistent(pool):
            return tuple(m for m in pool if predict(cells, state, action, m) == actual)

        survivors = consistent(self.models)
        if not survivors:
            survivors = consistent(PRIOR)
            if not survivors:
                raise ValueError("transition outside motion family")
            self.resets += 1
        self.models = survivors

    def choose(self, cells, state, goal, rng=None):
        path = rollout(cells, state, goal, self.models[0])
        if not path:
            return None
        if len(self.models) == 1:
            return path[0]
        if rng is not None:
            return rng.randrange(4)

        def score(action):
            outcomes = Counter(predict(cells, state, action, m) for m in self.models)
            # Expected survivors times pool size, then prefer planned progress.
            return sum(n*n for n in outcomes.values()), action != path[0]

        return min(range(4), key=score)
