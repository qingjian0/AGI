"""python probe_pair.py > probe-pair.json
Learn a fixed pair of interventions after a diagonal query by exhaustive
training accuracy. Assumes one exact integer hinge active at the anchor.
"""
from itertools import product, combinations
from math import gcd
from random import Random
import json
from adaptive_boundary import adaptive, fit

OPS = (lambda x,y:x, lambda x,y:y, min, max)


def direction(u, v):
    d = gcd(u, v)
    if not d:
        return None
    if (u, v) < (0, 0):
        d = -d
    return u//d, v//d


def train():
    # Simulated residual feedback. Only training uses operator labels.
    data = []
    for i, op in enumerate(OPS):
        for k, a in product((5, 17, 30), (-3, 1)):
            def response(x, y):
                return a*max(0, op(x,y)-k)
            data.append((i, a, {p:response(64+p[0],64+p[1])-response(64,64)
                                for p in product(range(-1,3), repeat=2)}))
    best = None
    for pair in combinations(sorted(set(data[0][2])-{(0,0)}), 2):
        table = {}
        for i, a, row in data:
            u, v = (row[p] for p in pair)
            key = direction(u,v)
            entry = (i,u//a,v//a)
            if key is None or table.setdefault(key,entry) != entry:
                break
        else:
            cost = sum(abs(x) for point in pair for x in point)
            if best is None or cost < best[0]:
                best = cost, pair, table
    assert best is not None
    return best[1:]


def recover(samples, ask, anchor, policy):
    c, u, v, t = fit(samples)
    def base(x,y):
        return c+u*x+v*y+t*x*y
    def residual(dx,dy):
        x,y = anchor+dx, anchor+dy
        return ask(x,y)-base(x,y)
    r = residual(0,0)
    if not r:
        return base
    pair, table = policy
    p,q = (residual(*point)-r for point in pair)
    entry = table.get(direction(p,q))
    if entry is None:
        return None
    i, m, n = entry
    a = p//m if m else q//n
    if not a or (a*m,a*n) != (p,q) or r%a:
        return None
    k = anchor-r//a
    if not 3 <= k < anchor:
        return None
    return lambda x,y: base(x,y)+a*max(0,OPS[i](x,y)-k)


def run():
    policy = train()
    result = {"fields":["passed_of_1024","total_queries"],'pair':policy[0], 'training_worlds':24}
    for name, bounds in [('stable',None),('near',(31,255)),
                         ('late',(257,400)),('outside',(520,700))]:
        rows = result[name] = {}
        for anchor in (256,512):
            for method in ('fixed','pair'):
                hits = queries = 0
                for seed in range(4):
                    rng = Random(300+seed)
                    for j in range(256):
                        c,u,v,t = (rng.randint(-9,9) for _ in range(4))
                        k = rng.randint(*bounds) if bounds else 3
                        a = rng.choice((-7,-2,4,9)) if bounds else 0
                        op = OPS[j%4]
                        def truth(x,y):
                            return c+u*x+v*y+t*x*y+a*max(0,op(x,y)-k)
                        samples = [(x,y,truth(x,y)) for x,y in product((-3,3),(-3,-1,1,3))]
                        seen = set()
                        def ask(x,y):
                            nonlocal queries
                            queries += 1
                            seen.add((x,y))
                            return truth(x,y)
                        if method == 'pair':
                            fn = recover(samples,ask,anchor,policy)
                        else:
                            fn = adaptive(samples,ask,limit=anchor,start=anchor)
                        grid = list(product((-11,20,170,420,751,907),repeat=2))
                        assert seen.isdisjoint(grid)
                        hits += fn is not None and all(fn(x,y)==truth(x,y) for x,y in grid)
                rows[method+str(anchor)] = [hits,queries]
                expected = name in ('stable','near') or (name=='late' and anchor==512)
                assert hits == 1024*expected
                assert queries == 1024*(1 if not expected or not bounds else
                                        (3 if method=='pair' else 4))
    return result


if __name__ == '__main__':
    print(json.dumps(run(),indent=2))
