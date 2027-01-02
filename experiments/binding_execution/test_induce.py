"""Generalization audit with fresh hidden piecewise functions."""
import json
import random
from pathlib import Path

from .induce import TEST, TRAIN, induce, routine


def audit():
    rng=random.Random(9347)
    report={}
    cases=[]
    for _ in range(128):
        a,b=rng.choice([(1,1),(1,-1),(2,1),(1,-2)])
        k=rng.randint(-3,3)
        d=rng.randint(2,5)
        slope=rng.choice([-2,-1,1,2])
        cases.append((a,b,k,d,slope))
    for family in ['period','bend','combined','square']:
        counts=[]
        wider=[]
        extra=[(x,y) for x in range(-10,11) for y in range(-10,11)]
        outside=[(x,y) for x,y in TEST if max(abs(x),abs(y))>10]
        for a,b,k,d,slope in cases:
            def target(x,y, a=a, b=b, d=d, family=family, k=k, slope=slope):
                z=a*x+b*y-k
                if family=='period':
                    return z//d
                if family=='bend':
                    return slope*abs(z)
                if family=='combined':
                    return slope*abs(z)//d
                return z*z
            spec=induce([(x,y,target(x,y)) for x,y in TRAIN])
            new=spec or induce([(x,y,target(x,y)) for x,y in extra])
            if new:
                g=routine(new)
                wider.append(all(g(new[1]*x+new[2]*y)==target(x,y) for x,y in outside))
            else:
                wider.append(False)
            if not spec:
                counts.append(None)
                continue
            f=routine(spec)
            _,aa,bb,*_=spec
            assert all(f(aa*x+bb*y)==target(x,y) for x,y in TRAIN)
            counts.append(sum(f(aa*x+bb*y)==target(x,y) for x,y in TEST))
        report[family+"_retry"]=[sum(wider),len(outside)]
        report[family]=[counts.count(len(TEST)),counts.count(None),counts]
    return report


if __name__=='__main__':
    report=audit()
    print({k:v[:2] for k,v in report.items()})
    Path(__file__).with_suffix('.json').write_text(json.dumps(report))
