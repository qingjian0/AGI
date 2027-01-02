"""Fresh environments and same-budget baseline. Evaluate only the 441-point pool."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .local_state import BUDGET, LATTICE, P, draw, fit, infer, mask
from .repair import repair, spaced, train


def worker(seed):
    order,prob=fit(seed)
    prior,net=train(seed,True)
    old=spaced(prior)
    assert np.all((prob>0)&(prob<1))
    r=np.random.default_rng(800000+seed)
    stats={}
    for kind in ('tiny','rect','ring','singleton','dual','clean'):
        for _ in range(48):
            box=draw(r,'rect' if kind=='rect' else 'tiny')
            change=mask(box,P)
            if kind=='ring':
                center=r.integers(-6,7,2)
                change=np.abs(P-center).max(1)==3
            if kind=='dual':
                change|=mask(draw(r,'tiny'),P)
            if kind=='singleton':
                change=(P==box[0]).all(1)
            if kind=='clean':
                change[:]=False
            target=change*int(r.choice([-8,-1,2,9]))
            for mode in ('old','lattice','memory','resume','joint','cautious'):
                used=set()
                def read(i, target=target, used=used):
                    assert i not in used and 0<=i<len(P)
                    used.add(i)
                    return target[i]
                if mode in ('old','lattice'):
                    def observe(x,y):
                        if max(abs(x),abs(y))>10:
                            return 0
                        return read((x+10)*21+y+10)
                    full,cache,_=repair(observe,old if mode=='old' else LATTICE,net,'verify')
                    assert len(cache)<=BUDGET
                    pred=full[:len(P)]
                    queries=len(cache)
                else:
                    pred,seen=infer(read,order,prob,mode)
                    assert len(used)==seen.sum()==BUDGET
                    assert np.array_equal(pred[seen],target[seen])
                    queries=len(used)
                bad=target!=pred
                key=kind+'/'+mode
                stats[key]=stats.get(key,np.zeros(5,int))+np.array([
                    any(target[i] for i in used),not bad.any(),bad.sum(),(bad&~change).sum(),queries],int)
    return {k:v.tolist() for k,v in stats.items()}


if __name__=='__main__':
    with ProcessPoolExecutor(8) as pool:
        rows=list(pool.map(worker,range(33201,33217)))
    totals={k:np.sum([row[k] for row in rows],0).tolist() for k in rows[0]}
    for k,v in totals.items():
        print(k,v)
    Path(__file__).with_suffix('.json').write_text(json.dumps({
        'fields': ['detected','exact','errors','false_positive','queries'],'totals': totals,'rows': rows}))
