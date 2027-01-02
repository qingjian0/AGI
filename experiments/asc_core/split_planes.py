"""python split_planes.py > split-planes.json
Two integer hinges with exact feedback and inactive support. Differences
between local affine pieces can isolate an individual signed hinge.
"""
from itertools import combinations, product
from random import Random
import json
from residual_plane import stacked, train, fit, OPS


def split(samples, ask, anchor, policy):
    cache = {}

    def read(x, y):
        if (x,y) not in cache:
            cache[x,y] = int(ask(x,y))
        return cache[x,y]

    prior = stacked(samples, read, anchor, policy)
    weights = fit(samples)
    if weights is None:
        return None
    c,u,v,t = map(int, weights)

    def base(x,y):
        return c+u*x+v*y+t*x*y

    def residual(x,y):
        return read(x,y)-base(x,y)

    directions = list(product((-anchor,0,anchor), repeat=2))
    directions.remove((0,0))
    for p in directions:
        read(*p)

    def agrees(fn):
        return fn is not None and all(fn(*p)==z for p,z in cache.items())

    # On an active ray, convex same-sign hinges have a monotone
    # activation predicate. Sample the first active integer to expose
    # an intermediate region hidden by the outer probes.
    if agrees(prior):
        for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)):
            if not residual(anchor*dx,anchor*dy):
                continue
            lo,hi = 0,anchor
            while hi-lo > 1:
                mid = (lo+hi)//2
                if residual(mid*dx,mid*dy):
                    hi = mid
                else:
                    lo = mid
            directions.append((hi*dx,hi*dy))
            if not agrees(prior):
                break
        if agrees(prior):
            return prior
    pieces = {(0,0,0)}
    for x,y in directions:
        r = residual(x,y)
        if r:
            a = residual(x+1,y)-r
            b = residual(x,y+1)-r
            pieces.add((a,b,r-a*x-b*y))
    terms = set()
    for first, second in combinations(sorted(pieces),2):
        a,b,d = (i-j for i,j in zip(first,second))
        if d and (a or b):
            sign = 1 if d < 0 else -1
            terms.add((sign*a,sign*b,sign*d))
    # Common output sign, but thresholds and slopes are independent.
    values = [residual(*p) for p in directions]
    sign = 1 if max(values)>0 else -1
    matches = []
    for one,two in combinations(sorted(terms),2):
        def predict(x,y, pair=(one,two)):
            return base(x,y)+sign*sum(max(0,a*x+b*y+d) for a,b,d in pair)
        if agrees(predict) and all(predict(x,y)==z for x,y,z in samples):
            matches.append(predict)
    return matches[0] if len(matches)==1 else None

def run():
    policy = train()
    results = {}
    grid = list(product((-901, -701, -19, 13, 731, 919), repeat=2))
    for kind in ('legacy', 'weighted', 'opposed', 'two_hinges', 'overlap', 'rotated', 'parallel', 'unseen'):
        test = grid + ([(x,13) for x in range(100,461,10)] if kind=='parallel' else [])
        rows = results[kind] = {}
        for method in (stacked, split):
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

                    if kind == "rotated":
                        a *= rng.choice((-1,1))
                        b *= rng.choice((-1,1))
                        h = rng.randint(120,400)
                        m,n = rng.choice(((1,0),(0,-1),(-1,0),(0,1)))
                    def truth(x,y):
                        z = max(0,a*x+b*y-k)
                        if kind == 'legacy':
                            z = max(0,OPS[index%4](x,y)-k)
                        elif kind == 'two_hinges':
                            z += max(0,-x-k)
                        elif kind == 'overlap':
                            z += max(0,x-k)
                        elif kind == "rotated":
                            z += max(0,m*x+n*y-h)
                        elif kind == "parallel":
                            z = max(0,x-k)+max(0,x-k-50)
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
                    assert seen.isdisjoint(test)
                    if fn is None:
                        row['rejected'] += 1
                        continue
                    row['passed'] += all(fn(x,y)==truth(x,y) for x,y in test)
                    # Reuse the same recovered operator twice without feedback.
                    row['composed'] += all(fn(fn(x,y),x)==truth(truth(x,y),x)
                                           for x,y in test)
        if kind in ('legacy','weighted','opposed','two_hinges','overlap','rotated','parallel'):
            assert rows['split']['passed']==rows['split']['composed']==1024, rows
    return results


if __name__ == '__main__':
    print(json.dumps(run(),indent=2))
