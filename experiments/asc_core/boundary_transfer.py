"""Conditional extension, run python boundary_transfer.py > boundary-transfer.json."""
from itertools import product
from random import Random
import json
from learned_tree import fit


def repair(samples, ask):
    w = fit(samples)
    if w is None:
        return None
    c,u,v,t = w
    def base(x,y):
        return c+u*x+v*y+t*x*y
    # Assumption: at most one positive-axis hinge, integer threshold 3..31.
    for axis in (0,1):
        def residual(n):
            x,y = (n,0) if axis == 0 else (0,n)
            return ask(x,y)-base(x,y)
        edge = residual(32)
        if edge:
            slope = residual(33)-edge
            if not slope or edge % slope:
                return None
            threshold = 32-edge//slope
            if not 3 <= threshold <= 31:
                return None
            return lambda x,y: base(x,y)+slope*max(0,(x,y)[axis]-threshold)
    return base


def run():
    rng = Random(34343)
    stats = {}
    for kind in ('stable','x','y','interaction','late'):
        row = stats[kind] = dict(tasks=1024,queries=0,base=0,repaired=0)
        for _ in range(1024):
            c,u,v,t = (rng.randint(-10,10) for _ in range(4))
            k = rng.randint(34,60) if kind=='late' else rng.randint(3,31)
            a = rng.choice([-3,-1,1,3])
            def truth(x,y):
                z = dict(stable=0,x=x,y=y,interaction=min(x,y),late=x)[kind]
                return c+u*x+v*y+t*x*y+a*max(0,z-k)
            def ask(x,y):
                row['queries']+=1
                return truth(x,y)
            samples = [(x,y,truth(x,y)) for x,y in product((-3,3),(-3,-1,1,3))]
            fn = repair(samples,ask)
            points = list(product((-70,-1,5,35,71),repeat=2))
            row['base'] += all(c+u*x+v*y+t*x*y==truth(x,y) for x,y in points)
            row['repaired'] += fn is not None and all(fn(x,y)==truth(x,y) for x,y in points)
    return stats


if __name__ == '__main__':
    print(json.dumps(run(),indent=2))
