"""OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src python -m experiments.binding_execution.local_state
Learn a shared conditional probability table over ternary local memory.
Assume a frozen accurate base and a single nonzero residual amplitude.
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .repair import BUDGET, P, draw, mask, spaced

D=np.array([(i,j) for i in (-1,0,1) for j in (-1,0,1) if i or j])
OFF=D@np.array([21,1])
VALID=(np.abs(P[:,None]+D)<=10).all(2)
NEAR=np.where(VALID,np.arange(len(P))[:,None]+OFF,len(P))
POW=3**np.arange(8)
LATTICE=spaced([i for i,(x,y) in enumerate(P) if x%3==0 and y%3==0])


def fit(seed):
    rng=np.random.default_rng(seed)
    # Fit empirical spatial coverage and masked local pseudo-likelihood.
    maps=np.array([mask(draw(rng,'tiny' if i%3 else 'rect'),P) for i in range(4096)])
    left=maps
    order=[]
    for _ in range(BUDGET):
        j=int(left.sum(0).argmax())
        order.append(j)
        left=left[~left[:,j]]
    assert len(set(order))==BUDGET
    counts=np.zeros((6561,2))
    for batch in np.array_split(maps,64):
        # 0 unknown, 1 unchanged, 2 changed.
        padded=np.pad(batch.astype(int)+1,((0,0),(0,1)))
        obs=padded[:,NEAR]
        for density in (.15,.5,.9):
            ids=((rng.random(obs.shape)<density)*obs)@POW
            counts+=np.bincount((2*ids+batch).ravel(),minlength=13122).reshape(-1,2)
    # Back off to counts of positive and negative observations for rare states.
    digits=np.arange(6561)[:,None]//POW%3
    group=(digits==2).sum(1)*9+(digits==1).sum(1)
    pooled=np.zeros((81,2))
    np.add.at(pooled,group,counts)
    prior=(pooled[:,1]+1)/(pooled.sum(1)+2)
    prob=(counts[:,1]+8*prior[group])/(counts.sum(1)+8)
    return np.array(order),prob


def infer(observe,order,prob,mode):
    states=np.zeros(441,int)
    used=np.zeros(441,bool)
    memory=np.zeros(441,int)
    amp=0
    rank=np.empty(441)
    rank.fill(-1)
    rank[order]=np.arange(BUDGET,0,-1)
    for step in range(BUDGET):
        if not amp or mode=='fixed':
            j=order[step]
        else:
            scores=prob[states]
            if mode=='resume':
                scores=np.where((rank>0)&(states==0),np.maximum(scores,.08),scores)
            if mode=='uncertain':
                scores=np.minimum(scores,1-scores)
            j=np.argmax(np.where(used,-1,scores+rank*1e-10))
        assert not used[j]
        used[j]=True
        v=observe(int(j))
        memory[j]=v
        if v:
            amp=v
        ids=VALID[j]
        states[NEAR[j,ids]]+=POW[::-1][ids]*(1+int(bool(v)))
    pred=memory.copy()
    if mode not in ('memory','resume'):
        pred[~used]=amp*(prob[states[~used]]>=(.98 if mode=="cautious" else .5))
    return pred,used


def worker(seed):
    order,prob=fit(51000+seed)
    # Replay exactly the previous test stream including unused random orders.
    r=np.random.default_rng(seed+90000)
    stats={}
    for kind in ('legacy','rect','tiny','diamond','clean','capped','cross'):
        for j in range(32):
            box=draw(r,kind)
            amp=int(r.choice([-5,-2,1,3]))
            if kind in ('legacy','capped'):
                truth=((P[:,0]>=3)&(P[:,0]<=7)&(P[:,1]>=0)).astype(int)
            elif kind=='diamond':
                truth=(np.abs(P-box.mean(0).astype(int)).sum(1)<=2)*amp
            elif kind=='cross':
                dist=np.abs(P-box.mean(0).astype(int))
                truth=((dist.min(1)==0)&(dist.max(1)<=3))*amp
            elif kind=='clean':
                truth=np.zeros(len(P),int)
            else:
                truth=mask(box,P)*amp
            random_order=r.choice(len(P),BUDGET,replace=False)
            for mode,plan in [('fixed',order),('memory',order),('resume',order),('uncertain',order),
                              ('joint',order),('cautious',order),('grid',np.array(LATTICE)),('random',random_order)]:
                pred,used=infer(truth.__getitem__,plan,prob,mode)
                error=pred!=truth
                key=kind+'/'+mode
                row=[np.any(truth[used]),not error.any(),error.sum(),
                     (error&(truth==0)).sum(),np.count_nonzero(truth),used.sum()]
                stats[key]=stats.get(key,np.zeros(6,int))+np.array(row,int)
    return {'seed': seed,'stats': {k:v.tolist() for k,v in stats.items()}}


if __name__=='__main__':
    with ProcessPoolExecutor(8) as pool:
        rows=list(pool.map(worker,range(9101,9117)))
    totals={k:np.sum([r['stats'][k] for r in rows],axis=0).tolist() for k in rows[0]['stats']}
    for k,v in totals.items():
        if k.split('/')[0] in ('tiny','rect','diamond','cross'):
            print(k,v[:4])
    Path(__file__).with_suffix('.json').write_text(json.dumps({
        'fields': ['detected','pool_exact','errors','false_positive','changed','queries'],'totals': totals,'runs': rows}))
