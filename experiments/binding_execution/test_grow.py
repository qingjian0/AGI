"""Fresh random expressions, independent reference and finite-grid collision audit."""
import json
import random
from pathlib import Path

from .grow import GRID, apply, fit, grow


def expression(r,n):
    if not n:
        return r.choice('xy1')
    if r.randrange(5)==0:
        return 'abs('+expression(r,n-1)+')'
    i=r.randrange(n)
    return '('+expression(r,i)+r.choice('+-*')+expression(r,n-1-i)+')'


def audit():
    layers=grow(2)
    for layer in layers:
        for sig,t in layer:
            assert tuple(apply(t,*p) for p in GRID)==sig
    r=random.Random(19001)
    held=[(x,y) for x in range(-8,9) for y in range(-8,9) if (x,y) not in GRID]
    import itertools
    outer=list(itertools.product(range(-4,5),repeat=2))
    held=[p for p in held if p not in outer]
    extended=grow(2,grid=outer)
    results=[]
    used=set()
    while len(results)<128:
        source=expression(r,4)
        if r.randrange(2):
            source='('+source+')//2'
        code=compile(source,'<generated>','eval')
        def ref(x,y, code=code):
            return eval(code,{'__builtins__':{},'abs':abs},{'x':x,'y':y})
        expected=tuple(ref(*p) for p in held)
        if expected in used or len(set(expected))<5:
            continue
        used.add(expected)
        order=r.sample(range(25),25)
        row=[source]
        for active,steps in [(False,1),(False,6),(True,6),(False,23)]:
            _idx,trace=fit(layers,ref,order,active,steps)
            t=trace[-1][1]
            assert t is not None
            row.append(sum(apply(t,*p)==v for p,v in zip(held,expected)))
        wider=[outer.index(GRID[i]) for i in order[:3]]
        wider+=sorted(set(range(len(outer)))-set(wider))
        _,trace=fit(extended,ref,wider,True,6,grid=outer)
        t=trace[-1][1]
        row.append(sum(apply(t,*p)==v for p,v in zip(held,expected)))
        results.append(row)
    print([sum(row[i]==len(held) for row in results) for i in range(1,6)])
    return {'held': len(held),'fields': ['formula','initial3','random8','active8','full25','wide_active8'],'rows': results}


if __name__=='__main__':
    Path(__file__).with_suffix('.json').write_text(json.dumps(audit()))
