"""python probe_gate.py > probe-gate.json. Exact-feedback CPU benchmark.
Tune a scalar threshold on maximum absolute prediction error.
Internal model evaluations are free in the external query count.
"""
from split_planes import stacked, split, fit, train, OPS
from itertools import product
from random import Random
import json


def route(samples, ask, anchor, policy, threshold, axes=True):
    cache = {}

    def read(x,y):
        if (x,y) not in cache:
            cache[x,y] = int(ask(x,y))
        return cache[x,y]

    prior = stacked(samples, read, anchor, policy)
    if prior is None:
        return split(samples, read, anchor, policy)
    c,u,v,t = map(int,fit(samples))

    def predicted(x,y):
        return prior(x,y)-(c+u*x+v*y+t*x*y)

    for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)):
        x,y = anchor*dx,anchor*dy
        if abs(read(x,y)-prior(x,y)) > threshold:
            return split(samples, read, anchor, policy)
        if not axes or not predicted(x,y):
            continue
        # Binary search the prior, then pay for just one observation.
        lo,hi = 0,anchor
        while hi-lo>1:
            mid = (hi+lo)//2
            if predicted(mid*dx,mid*dy):
                hi = mid
            else:
                lo = mid
        x,y = hi*dx,hi*dy
        if abs(read(x,y)-prior(x,y)) > threshold:
            return split(samples, read, anchor, policy)
    return prior


def worlds(kind, seed, count):
    rng = Random(seed)
    for index in range(count):
        c,u,v,t = (rng.randint(-3,3) for _ in range(4))
        a,b = (rng.randint(1,19) for _ in range(2))
        if kind == 'opposed':
            b = -b
        k = rng.randint(120,400)
        s = rng.choice((-3,1,5))
        if kind == 'rotated':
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
            elif kind == 'rotated':
                z += max(0,m*x+n*y-h)
            elif kind == 'parallel':
                z = max(0,x-k)+max(0,x-k-50)
            elif kind == 'shift':
                z = max(0,-y-k)+max(0,-y-k-12)
            elif kind == 'unseen':
                z = max(0,x-650)
            return c+u*x+v*y+t*x*y+s*z

        samples = [(x,y,truth(x,y)) for x,y in product((-3,3),(-3,-1,1,3))]
        yield samples,truth


KINDS = ('legacy','weighted','opposed','two_hinges','overlap','rotated','parallel','unseen')


def measure(kind, seeds, count, method):
    row = dict(tasks=0, queries=0, passed=0, composed=0, rejected=0)
    grid = list(product((-901,-701,-19,13,731,919),repeat=2))
    if kind=='parallel':
        grid += [(x,13) for x in range(100,461,10)]
    if kind=='shift':
        grid += [(13,-y) for y in range(100,461,5)]
    for seed in seeds:
        for samples,truth in worlds(kind,seed,count):
            seen = set()

            def ask(x,y):
                row['queries'] += 1
                seen.add((x,y))
                return truth(x,y)

            fn = method(samples,ask)
            assert seen.isdisjoint(grid)
            row['tasks'] += 1
            if fn is None:
                row['rejected'] += 1
                continue
            row['passed'] += all(fn(x,y)==truth(x,y) for x,y in grid)
            row['composed'] += all(fn(fn(x,y),x)==truth(truth(x,y),x) for x,y in grid)
    return row


def run():
    policy = train()
    # Select threshold by training errors, breaking ties by query count.
    scores = {}
    for threshold in (0,1,4,16,64):
        rows = [measure(k,[9017],32,lambda s,q:route(s,q,512,policy,threshold))
                for k in KINDS[:-1]]
        scores[threshold] = [sum(r['tasks']-r['passed'] for r in rows),
                             sum(r['queries'] for r in rows)]
    best = min(scores,key=scores.get)
    methods = dict(full=lambda s,q:split(s,q,512,policy),
                   endpoints=lambda s,q:route(s,q,512,policy,best,False),
                   gated=lambda s,q:route(s,q,512,policy,best))
    results = {k:{m:measure(k,range(547,551),256,f) for m,f in methods.items()}
               for k in KINDS+('shift',)}
    return dict(training_errors_queries=scores,threshold=best,results=results)


if __name__ == '__main__':
    print(json.dumps(run(),indent=2))
