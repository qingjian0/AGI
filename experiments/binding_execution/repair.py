"""OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src python -m experiments.binding_execution.repair
Frozen adaptive base. Learn probe order and a residual gate, not the base.
One stationary, constant-amplitude change per episode. No change location labels
at test time. Boundary search assumes contiguous axis slices.
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .adaptive import HELD, POOL, learn, predict

OUTER={p:i+len(POOL) for i,p in enumerate(HELD)}
P=np.array(POOL)
H=np.array(HELD)
ALL=np.vstack((P,H))
BUDGET=72


def mask(box,points):
    return ((points>=box[0])&(points<=box[1])).all(-1)


def draw(r,kind):
    width=r.integers(3,8,2) if kind!='tiny' else r.integers(1,3,2)
    lo=r.integers(-9,11-width)
    return np.array([lo,lo+width-1])


def features(points,box):
    # Four signed offsets to extremes of observed nonzero residuals.
    return np.column_stack((points-box[0],box[1]-points)).clip(-3,3).astype(float)


def train(seed,mixed=False):
    r=np.random.default_rng(seed)
    # Fit order greedily to empirical coverage of training changes only.
    maps=np.array([mask(draw(r,'rect'),P) for _ in range(1024)])
    order=[]
    remaining=maps.copy()
    for _ in range(BUDGET):
        gain=remaining.sum(0)
        if gain.max()==0:
            break
        j=int(gain.argmax())
        order.append(j)
        remaining=remaining[~remaining[:,j]]
    # Completion labels come from dense training residuals.
    w=r.normal(0,.3,(4,24))
    b=np.zeros(24)
    v=r.normal(0,.3,24)
    c=np.zeros(1)
    params=[w,b,v,c]
    m=[0]*4
    u=[0]*4
    for _ in range(600):
        box=draw(r,'tiny' if mixed and _%3==0 else 'rect')
        pts=r.integers(box[0]-2,box[1]+3,(256,2))
        x=features(pts,box)
        y=mask(box,pts)
        h=np.tanh(x@w+b)
        g=(1/(1+np.exp(-(h@v+c)))-y)/len(x)
        dh=(g[:,None]*v)*(1-h*h)
        for j,d in enumerate([x.T@dh,dh.sum(0),h.T@g,np.array([g.sum()])]):
            m[j]=.9*m[j]+.1*d
            u[j]=.999*u[j]+.001*d*d
            params[j]-=.015*m[j]/(np.sqrt(u[j])+1e-8)
    return order,params


def spaced(start):
    ids=start.copy()
    dist=np.full(len(P),10000)
    for i in ids:
        dist=np.minimum(dist,((P-P[i])**2).sum(1))
    while len(ids)<BUDGET:
        i=int(dist.argmax())
        ids.append(i)
        dist=np.minimum(dist,((P-P[i])**2).sum(1))
    return ids


def repair(observe,order,net,mode,wide=False):
    cache={}
    def read(p):
        k=tuple(map(int,p))
        if k not in cache:
            assert len(cache)<BUDGET
            cache[k]=observe(*k)
        return cache[k]
    for i in order:
        amp=read(P[i])
        if amp and mode!='cache':
            break
    pos=np.array([p for p in cache if cache[p]])
    if mode=='cache' or not len(pos):
        return np.array([cache.get(tuple(p),0) for p in ALL]),cache,False
    pivot=pos[0]
    amp=read(pivot)
    if mode!='passive':
        for axis in range(2):
            for sign in (-1,1):
                low,high=0,11-sign*int(pivot[axis])
                while low+1<high and len(cache)<BUDGET:
                    mid=(low+high)//2
                    p=pivot.copy()
                    p[axis]+=sign*mid
                    if read(p)==amp:
                        low=mid
                    else:
                        high=mid
    else:
        for i in order:
            read(P[i])
    pos=np.array([p for p in cache if cache[p]])
    lo,hi=pos.min(0),pos.max(0)
    if mode in ('mixed','extend','hybrid','verify'):
        if mode in ('hybrid','verify'):
            # Check corners and exterior of slices for evidence against a box.
            probes=[tuple(lo),tuple(hi),(lo[0],hi[1]),(hi[0],lo[1])]
            for ax in (0,1):
                for val in (lo[ax]-1,hi[ax]+1):
                    for side in (lo,hi):
                        q=side.copy()
                        q[ax]=val
                        if -10<=val<=10:
                            probes.append(tuple(q))
            for q in probes:
                if len(cache)<BUDGET:
                    read(q)
            if (mode=='verify' and max(hi-lo)<=4) or any((all(lo<=p) and all(hi>=p))!=(z==amp) for p,z in cache.items()):
                # Recover the connected component within the remaining budget.
                todo=[p for p,z in cache.items() if z]
                visited=set()
                while todo and len(cache)<BUDGET:
                    x,y=todo.pop()
                    if (x,y) in visited:
                        continue
                    visited.add((x,y))
                    for q in ((x+1,y),(x-1,y),(x,y+1),(x,y-1)):
                        if max(map(abs,q))<=10 and len(cache)<BUDGET and read(q):
                            todo.append(q)
                return np.array([cache.get(tuple(p),0) for p in ALL]),cache,False
        if mode=='verify':
            # Permit a one-cell halo. Extend only if continuation is observed.
            for axis in (0,1):
                for side,sign in ((lo,-1),(hi,1)):
                    if side[axis]==10*sign and len(cache)<BUDGET:
                        q=pivot.copy()
                        q[axis]=11*sign
                        if read(q)==amp:
                            if wide:
                                low,high=11,17
                                while low+1<high and len(cache)<BUDGET:
                                    mid=(low+high)//2
                                    q[axis]=sign*mid
                                    if read(q)==amp:
                                        low=mid
                                    else:
                                        high=mid
                                side[axis]=sign*low
                            else:
                                side[axis]=16*sign
        if mode in ('extend','hybrid'):
            lo=np.where(lo==-10,-16,lo)
            hi=np.where(hi==10,16,hi)
    if mode=='checked':
        for p in ((lo[0],hi[1]),(hi[0],lo[1]),tuple(lo),tuple(hi)):
            if len(cache)<BUDGET:
                read(p)
        if any((all(lo<=p) and all(hi>=p))!=(z==amp) for p,z in cache.items()):
            # Reject an inconsistent update; preserve the frozen model.
            return np.zeros(len(ALL),int),cache,True
    if mode=='explicit':
        return mask((lo,hi),ALL)*amp,cache,False
    w,b,v,c=net
    return ((np.tanh(features(ALL,(lo,hi))@w+b)@v+c)>=0)*amp,cache,False


def worker(seed):
    r=np.random.default_rng(seed+90000)
    prefix,net=train(seed)
    mixed=train(seed,True)[1]
    trained=spaced(prefix)
    uniform=spaced([220])
    lattice=spaced([i for i,(x,y) in enumerate(P) if x%3==0 and y%3==0])
    # Independently fit and freeze pre-change behavior.
    k=seed%7-3
    def original(x,y):
        return x*x+y*y+k
    base,n,_,_=learn(original)
    old=np.array([predict(base,p) for p in ALL])
    assert np.array_equal(old,[original(*p) for p in ALL])
    stats={}
    for kind in ('legacy','rect','tiny','diamond','clean','capped'):
        for j in range(32):
            box=draw(r,kind)
            amp=int(r.choice([-5,-2,1,3]))
            if kind in ('legacy','capped'):
                truth=((ALL[:,0]>=3)&(ALL[:,0]<=7)&(ALL[:,1]>=0)).astype(int)
                if kind=='capped': truth*=ALL[:,1]<=10
            elif kind=='diamond':
                truth=(np.abs(ALL-box.mean(0).astype(int)).sum(1)<=2)*amp
            elif kind=='clean':
                truth=np.zeros(len(ALL),int)
            else:
                truth=mask(box,ALL)*amp
            def observe(x,y, truth=truth):
                idx=(x+10)*21+y+10 if max(abs(x),abs(y))<=10 else OUTER[x,y]
                return original(x,y)+int(truth[idx])-predict(base,(x,y))
            random_order=r.choice(len(P),BUDGET,replace=False).tolist()
            for mode,order in [('cache',trained),('passive',trained),('random',random_order),
                               ('uniform',uniform),('learned',trained),('explicit',trained),('checked',trained),('mixed',trained),('extend',trained),('hybrid',trained),('verify',trained),('lattice',lattice)]:
                pred,cache,reject=repair(observe,order,mixed if mode in ('mixed','extend','hybrid','verify','lattice') else net,'verify' if mode=='lattice' else mode)
                # Compare on the same complete domains. Also report unseen errors.
                unseen=np.ones(len(P),bool)
                for x,y in cache:
                    if max(abs(x),abs(y))<=10:
                        unseen[(x+10)*21+y+10]=False
                ok=pred==truth
                row=[any(cache.values()),ok[:len(P)].all(),ok[len(P):].all(),
                     ok.all(),((truth==0)&~ok).sum(),len(cache),reject,
                     (~ok[:len(P)]&unseen).sum(),unseen.sum(),sum(p in OUTER for p in cache)]
                key=kind+'/'+mode
                stats[key]=stats.get(key,np.zeros(len(row),int))+np.array(row,int)
    return {'seed': seed,'base_queries': n,'order': prefix,'stats': {k:v.tolist() for k,v in stats.items()}}


if __name__=='__main__':
    with ProcessPoolExecutor(8) as pool:
        rows=list(pool.map(worker,range(9101,9117)))
    totals={k:np.sum([r['stats'][k] for r in rows],axis=0).tolist() for k in rows[0]['stats']}
    for k,v in totals.items():
        print(k,v[:7])
    Path(__file__).with_suffix('.json').write_text(json.dumps({
        'fields': ['detected','pool_exact','outer_exact','all_exact','damaged_points','queries','rejected',
                'unqueried_errors','unqueried_points','halo_queries'],'totals': totals,'runs': [{'seed': r["seed"],'base_queries': r["base_queries"],'stats': {k:v for k,v in r["stats"].items() if k.endswith("/verify")}} for r in rows]}))
