"""PYTHONPATH=.:src python -m experiments.binding_execution.adaptive
Exact integer projection discovery. Compete Newton differences and
piecewise-periodic increments. All queries inside [-10,10]^2.
"""
import json
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise, product
from math import comb, gcd
from pathlib import Path

from .induce import TEST, TRAIN, induce, routine

POOL=list(product(range(-10,11),repeat=2))
HELD=[p for p in TEST if max(map(abs,p))>10]
START=list(product(range(-2,3),repeat=2))
AXES=[(a,b) for a,b in product(range(3),range(-2,3))
      if gcd(a,b)==1 and (a or b>0)]
INDEX={}
for axis in AXES:
    a,b=axis
    lookup={}
    for x,y in POOL:
        lookup.setdefault(a*x+b*y,(x,y))
    INDEX[axis]=lookup


def collapse(rows):
    result={}
    for a,b in AXES:
        vals={}
        for (x,y),v in rows.items():
            z=a*x+b*y
            if vals.setdefault(z,v)!=v:
                break
        else:
            result[a,b]=vals
    return result


def candidates(rows,axes):
    bank=[]
    for (a,b),vals in axes.items():
        lo=hi=0
        while lo-1 in vals:
            lo-=1
        while hi+1 in vals:
            hi+=1
        seq=[vals[i] for i in range(lo,hi+1)]
        coef=[]
        for degree in range(6):
            if len(seq)<3:
                break
            coef.append(seq[0])
            if len(set(seq))==1:
                def poly(z,c=tuple(coef),start=lo):
                    total,term=0,1
                    for i,v in enumerate(c):
                        total+=term*v
                        term=term*(z-start-i)//(i+1)
                    return total
                if all(poly(z)==v for z,v in vals.items()):
                    bank.append((degree+1,(a,b),'degree'+str(degree),poly))
                break
            seq=[y-x for x,y in pairwise(seq)]
        # Reuse the old periodic solver on one projected contiguous interval.
        spec=induce([(z,0,vals[z]) for z in range(lo,hi+1)])
        if spec:
            f=routine(spec)
            if all(f(z)==v for z,v in vals.items()):
                bank.append((spec[0],(a,b),'period',f))
    return sorted(bank,key=lambda h:h[:3])


def predict(h,p):
    if h[1] is None:
        return h[3](*p)
    a,b=h[1]
    return h[3](a*p[0]+b*p[1])


def choose(rows,axes,bank,diverse):
    if len(axes)>1 and not bank:
        # Distinguish projected coordinates that still predict constant data.
        for p in ((10,10),(10,-10),(10,0),(0,10),(-10,10),(-10,-10)):
            if p not in rows:
                return p
    if not axes:
        return None
    if len(bank)>1 and diverse:
        def split(p):
            return -sum(n*n for n in Counter(predict(h,p) for h in bank).values())
        best=max(POOL,key=split)
        if split(best)>-len(bank)**2:
            return best
    if bank:
        # Independent boundary challenges even for a single explanation.
        a,b=bank[0][1]
        lookup=INDEX[a,b]
        for z in (min(lookup),max(lookup),min(lookup)+1,max(lookup)-1):
            if z not in axes[a,b]:
                return lookup[z]
        return None
    # Seek the next missing coordinate adjacent to the observed interval.
    gains=Counter()
    for axis,vals in axes.items():
        for sign in (-1,1):
            z=0
            while z in vals:
                z+=sign
            if z in INDEX[axis]:
                gains[INDEX[axis][z]]+=1
    return max(gains,key=gains.get) if gains else None


def tensor(rows):
    # Mixed forward differences; reserve last row and column for validation.
    radius=3 if all(p in rows for p in product(range(-3,4),repeat=2)) else 2
    n=2*radius
    coeff={}
    for i in range(n):
        for j in range(n-i):
            coeff[i,j]=sum((-1)**(i+j-u-v)*comb(i,u)*comb(j,v)*rows[u-radius,v-radius]
                           for u in range(i+1) for v in range(j+1))
    terms=[(i,j,c) for (i,j),c in coeff.items() if c]
    def basis(z):
        values=[1]
        for k in range(1,n):
            values.append(values[-1]*(z+radius-k+1)//k)
        return values
    def fn(x,y):
        a,b=basis(x),basis(y)
        return sum(c*a[i]*b[j] for i,j,c in terms)
    if all(fn(*p)==v for p,v in rows.items()):
        return (len(terms),None,'mixed',fn)


def learn(target,diverse=True,cap=72):
    rows={p:target(*p) for p in START}
    revisions=splits=0
    while True:
        axes=collapse(rows)
        bank=candidates(rows,axes)
        if len(rows)>=cap:
            break
        if not bank:
            mixed=tensor(rows)
            if mixed:
                bank=[mixed]
                p=next((q for q in ((10,10),(10,-10),(-10,10),(-10,-10)) if q not in rows),None)
            else:
                p=choose(rows,axes,bank,diverse)
                if not axes:
                    missing=[q for q in product(range(-3,4),repeat=2) if q not in rows]
                    if missing:
                        p=missing[0]
        else:
            p=choose(rows,axes,bank,diverse)
        if p is None:
            break
        assert p not in rows and p in POOL
        rows[p]=target(*p)
        if bank:
            splits+=len({predict(h,p) for h in bank})>1
            revisions+=predict(bank[0],p)!=rows[p]
    return (bank[0] if bank else None),len(rows),revisions,splits


def cases(seed):
    rng=random.Random(seed)
    return [(rng.choice([(1,1),(1,-1),(2,1),(1,-2)]),rng.randint(-3,3),
             rng.randint(2,5),rng.choice([-2,-1,1,2])) for _ in range(128)]


def worker(family):
    rows=[]
    for i,((a,b),k,d,s) in enumerate(cases(9347)):
        def target(x,y, a=a, b=b, d=d, k=k, s=s):
            z=a*x+b*y-k
            if family=='period': return z//d
            if family=='bend': return s*abs(z)
            if family=='combined': return s*abs(z)//d
            if family=='square': return z*z
            if family=='cubic': return s*z**3-z+2
            if family=='quartic': return z**4+s*z*z-k
            if family=='two_axis': return x*x+y*y+k
            if family=="seventh": return z**7
            return z**5
        truth=[target(*p) for p in HELD]
        def check(h, truth=truth):
            return -1 if h is None else int(all(predict(h,p)==v for p,v in zip(HELD,truth)))
        baseline=induce([(x,y,target(x,y)) for x,y in TRAIN])
        old=check((0,baseline[1:3],'old',routine(baseline)) if baseline else None)
        h,n,rev,split=learn(target)
        rng=random.Random(8500+i)
        sample=START+rng.sample([p for p in POOL if p not in START],n-len(START))
        obs={p:target(*p) for p in sample}
        random_bank=candidates(obs,collapse(obs))
        if not random_bank and (m:=tensor(obs)): random_bank=[m]
        initial={p:obs[p] for p in START}
        first=candidates(initial,collapse(initial))
        if not first and (m:=tensor(initial)): first=[m]
        rows.append([old,check(first[0] if first else None),check(random_bank[0] if random_bank else None),
                     check(h),n,rev,split])
    return {'counts': [[col.count(1),col.count(0),col.count(-1)] for col in list(zip(*rows))[:4]],
                'observations': sum(r[4] for r in rows),'revisions': sum(r[5] for r in rows),
                'splits': sum(r[6] for r in rows),'rows': rows}


if __name__=='__main__':
    names=['period','bend','combined','square','cubic','quartic','two_axis','fifth','seventh']
    with ProcessPoolExecutor(8) as pool:
        data=dict(zip(names,pool.map(worker,names)))
    for k,v in data.items():
        print(k,v['counts'],v['observations'],v['revisions'],v['splits'])
    Path(__file__).with_suffix('.json').write_text(json.dumps({
        'fields': ['old169','initial25','random_matched','adaptive','queries','revisions','splits'],
        'counts': ['perfect','wrong','no_model'],'held': len(HELD),'data': data}))
