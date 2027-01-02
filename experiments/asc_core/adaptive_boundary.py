"""Run python adaptive_boundary.py. Exact feedback, one positive hinge.
On the diagonal x,y,min,max coincide. Decrement each coordinate separately
to identify which inputs control the residual. No task labels at inference.
"""
from itertools import product
from random import Random
import json

from boundary_transfer import repair
from learned_tree import fit


def adaptive(samples, ask, limit=256, start=4):
    w = fit(samples)
    if w is None:
        return None
    c, u, v, t = w

    def base(x, y):
        return c + u*x + v*y + t*x*y

    def residual(x, y):
        return ask(x, y) - base(x, y)

    n = start
    while n <= limit:
        r = residual(n, n)
        if r:
            delta = residual(n+2, n+2) - r
            if delta % 2:
                return None
            slope = delta // 2
            if not slope or r % slope:
                return None
            k = n - r // slope
            if not 3 <= k < n:
                return None
            changes = (r-residual(n-1, n), r-residual(n, n-1))
            op = {(slope, 0): lambda x, y: x,
                  (0, slope): lambda x, y: y,
                  (slope, slope): min, (0, 0): max}.get(changes)
            if op is None:
                return None
            return lambda x, y: base(x, y) + slope*max(0, op(x, y)-k)
        n *= 2
    # No change observed within budget. Extrapolation remains unverified.
    return base


def evaluate():
    rng = Random(34343)
    stats = {}
    for kind in ('stable', 'x', 'y', 'interaction', 'late', 'max', 'far', 'beyond'):
        row = stats[kind] = {'tasks': 1024, 'old': 0, 'new': 0,
                             'old_queries': 0, 'new_queries': 0, 'fixed': 0, 'fixed_queries': 0}
        for _ in range(1024):
            c, u, v, t = (rng.randint(-10, 10) for _ in range(4))
            bounds = {'late': (34, 60), 'far': (65, 255),
                      'beyond': (257, 400)}.get(kind, (3, 31))
            k = rng.randint(*bounds)
            a = rng.choice([-3, -1, 1, 3])

            def truth(x, y):
                z = dict(stable=0, x=x, y=y, interaction=min(x, y),
                         late=x, max=max(x, y), far=y, beyond=x)[kind]
                return c+u*x+v*y+t*x*y+a*max(0, z-k)

            samples = [(x, y, truth(x, y)) for x, y in product((-3, 3), (-3, -1, 1, 3))]
            grid = (-70, -1, 5, 35, 71)
            if kind in ('far', 'beyond'):
                grid += (401, 502)
            for label, method in [('old', repair), ('new', adaptive), ('fixed', lambda s, q: adaptive(s, q, start=256))]:
                seen = set()

                def ask(x, y):
                    seen.add((x, y))
                    row[label+'_queries'] += 1
                    return truth(x, y)

                fn = method(samples, ask)
                assert seen.isdisjoint(product(grid, repeat=2))
                row[label] += fn is not None and all(
                    fn(x, y) == truth(x, y) for x, y in product(grid, repeat=2))
        assert row['fixed'] == row['new'] == (0 if kind == 'beyond' else 1024)
    return stats


if __name__ == '__main__':
    print(json.dumps(evaluate(), indent=2))
