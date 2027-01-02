"""python residual_plane.py > residual-plane.json
Extend probe_pair with up to two signed affine hinges. Exact integer feedback.
Validation covers queried points only. No guarantee outside probe reach.
"""
import json
from itertools import product
from random import Random
from probe_pair import fit, train, recover, OPS


def extend(samples, ask, anchor, policy, depth=1):
    cache = {}

    def observe(x, y):
        if (x, y) not in cache:
            cache[x, y] = ask(x, y)
        return cache[x, y]

    old = recover(samples, observe, anchor, policy)
    weights = fit(samples)
    if weights is None:
        return None
    c, u, v, t = map(int, weights)

    def base(x, y):
        return c + u*x + v*y + t*x*y

    def residual(x, y):
        return int(observe(x, y)) - base(x, y)

    corners = list(product((-anchor, anchor), repeat=2))
    for point in corners:
        observe(*point)

    def consistent(fn):
        return fn is not None and all(fn(*p) == z for p, z in cache.items())

    if consistent(old):
        return old
    x, y = max(corners, key=lambda p: abs(residual(*p)))
    r = residual(x, y)
    if not r:
        return None
    # Move one unit outward to stay in the active half-space.
    sx, sy = (1 if x > 0 else -1), (1 if y > 0 else -1)
    a = sx*(residual(x+sx, y)-r)
    b = sy*(residual(x, y+sy)-r)
    offset = r-a*x-b*y
    sign = 1 if r > 0 else -1

    def learned(i, j):
        return base(i, j)+sign*max(0, sign*(a*i+b*j+offset))

    if consistent(learned):
        return learned
    if depth == 1:
        return None

    def remainder(i, j):
        return int(observe(i,j))-learned(i,j)

    support = [(i,j,int(z)-learned(i,j)) for i,j,z in samples]
    extra = extend(support, remainder, anchor, policy, depth-1)
    if extra is None:
        return None

    def combined(i,j):
        return learned(i,j)+extra(i,j)

    return combined if consistent(combined) else None


def stacked(samples, ask, anchor, policy):
    return extend(samples, ask, anchor, policy, depth=2)


def run():
    policy = train()
    results = {}
    grid = list(product((-901, -701, -19, 13, 731, 919), repeat=2))
    for kind in ('legacy', 'weighted', 'opposed', 'two_hinges', 'overlap', 'unseen'):
        rows = results[kind] = {}
        for method in (recover, extend, stacked):
            row = rows[method.__name__] = dict(tasks=0, queries=0, passed=0,
                                                rejected=0, composed=0)
            for seed in range(4):
                rng = Random(seed+547)
                for index in range(256):
                    c,u,v,t = (rng.randint(-3,3) for _ in range(4))
                    a,b = (rng.randint(1,19) for _ in range(2))
                    if kind == 'opposed':
                        b = -b
                    k = rng.randint(120,400)
                    s = rng.choice((-3,1,5))

                    def truth(x,y):
                        z = max(0,a*x+b*y-k)
                        if kind == 'legacy':
                            z = max(0,OPS[index%4](x,y)-k)
                        elif kind == 'two_hinges':
                            z += max(0,-x-k)
                        elif kind == 'overlap':
                            z += max(0,x-k)
                        elif kind == 'unseen':
                            z = max(0,x-650)
                        return c+u*x+v*y+t*x*y+s*z

                    seen = set()
                    def ask(x,y):
                        row['queries'] += 1
                        seen.add((x,y))
                        return truth(x,y)

                    samples = [(x,y,truth(x,y)) for x,y in product((-3,3),(-3,-1,1,3))]
                    fn = method(samples, ask, 512, policy)
                    row['tasks'] += 1
                    assert seen.isdisjoint(grid)
                    if fn is None:
                        row['rejected'] += 1
                        continue
                    row['passed'] += all(fn(x,y)==truth(x,y) for x,y in grid)
                    # Reuse the same recovered operator twice without feedback.
                    row['composed'] += all(fn(fn(x,y),x)==truth(truth(x,y),x)
                                           for x,y in grid)
        if kind in ('legacy','weighted','opposed'):
            assert rows['extend']['passed'] == rows['extend']['composed'] == 1024
        if kind == 'unseen':
            assert rows['extend']['passed'] == 0
        expected = 1024 if kind in ('legacy','weighted','opposed','two_hinges') else 0
        assert rows['stacked']['passed'] == expected
        if expected:
            assert rows['stacked']['composed'] == expected
    return results


if __name__ == '__main__':
    print(json.dumps(run(),indent=2))
