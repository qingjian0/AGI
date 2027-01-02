"""Matched raw observation budgets: unknown affine-patch syndromes vs OMP."""
import gzip
import json
import random
import time
from pathlib import Path

import numpy as np

from agi_ai.affine_patch import induce_affine_patch, majority
from agi_ai.sparse_walsh import _pursuit

SEEDS = (18013, 18019, 18031, 18041, 18043)
DIMENSIONS = (10, 14)
CONDITIONS = ('rank2', 'rank3', 'independent_noise', 'persistent_noise', 'union', 'single', 'late')
ARMS = (('random_omp', 1), ('random_omp', 3), ('syndrome', 1), ('syndrome', 3))
BUDGET = 384
AUDIT = 96
RANK_CAP = 3
AMP = 5.


def rank_constraints(n,r,rng):
    span={0}
    out=[]
    while len(out)<r:
        a=rng.randrange(1,1<<n)
        if a not in span:
            out.append(a)
            span |= {a ^ s for s in span}
    return out


def patch(n,rank,rng):
    a=rng.randrange(1<<n)
    s=rank_constraints(n,rank,rng)
    return np.array([all(((x ^ a)&k).bit_count()%2==0 for k in s)
                     for x in range(1<<n)], dtype=bool)


def world(n,condition,seed):
    rng=random.Random(seed)
    truth=patch(n,2 if condition=='rank2' else 3,rng)
    if condition=='union':
        truth |= patch(n,3,rng)
    if condition=='single':
        truth[:]=False
        truth[rng.randrange(1<<n)]=True
    future=truth.copy()
    if condition=='late':
        future ^= patch(n,3,rng)
    persistent=set(rng.sample(range(1<<n),(1<<n)//10)) if condition=='persistent_noise' else set()
    return truth,future,persistent


class Oracle:
    def __init__(self,truth,persistent,condition,seed):
        self.truth=truth
        self.persistent=persistent
        self.independent=condition=='independent_noise'
        self.rng=random.Random(seed)
        self.calls=0

    def __call__(self,x):
        self.calls += 1
        value=bool(self.truth[x])
        if x in self.persistent or self.independent and self.rng.random()<.1:
            value=not value
        return AMP*value


class Ledger:
    def __init__(self,oracle,repeats,limit):
        self.oracle=oracle
        self.repeats=repeats
        self.limit=limit
        self.data={}

    def read(self,x):
        if x not in self.data:
            if self.oracle.calls+self.repeats>self.limit:
                return None
            self.data[x]=majority([self.oracle(x) for _ in range(self.repeats)])
        return self.data[x]


def propose(n,method,repeats,truth,persistent,cond,seed):
    oracle=Oracle(truth,persistent,cond,seed+101)
    ledger=Ledger(oracle,repeats,BUDGET)
    rng=random.Random(seed)
    order=list(range(1<<n))
    rng.shuffle(order)
    begin=time.perf_counter()
    if method in ('syndrome','syndrome_early'):
        anchor=None
        for p in order:
            v=ledger.read(p)
            if v is None:
                break
            if v!=0:
                anchor=p
                break
        if anchor is None:
            proposal=np.zeros(1<<n,dtype=bool)
            status='no_anchor'
        else:
            amp=ledger.data[anchor]

            def member(x):
                v=ledger.read(x)
                return None if v is None else v==amp

            candidate=induce_affine_patch(n,anchor,amp,member,rank_cap=RANK_CAP,
                                            check_all=method != 'syndrome_early')
            if candidate is None:
                proposal=None
                status='unresolved'
            else:
                proposal=np.array([candidate.predict(x)!=0 for x in range(1<<n)])
                status='rank'+str(candidate.rank)
    else:
        proposal=None
        status='omp'
    # Fill all remaining raw discovery allowance with independent uniform
    # distinct points. The active candidate is frozen before this filler.
    construction_calls=oracle.calls
    for p in order:
        if oracle.calls>=BUDGET:
            break
        ledger.read(p)
    assert oracle.calls==BUDGET
    if method=='random_omp':
        fit=_pursuit(n,{x:v for x,v in ledger.data.items() if v is not None},8)
        # Given binary constant-amplitude prior, estimate level from observed
        # values (AMP not handed to fitter); project approximate fit to levels.
        level=max(ledger.data.values())
        if level:
            pp=np.array([fit.predict(x) for x in range(1<<n)])
            proposal=pp>level/2
        else:
            proposal=np.zeros(1<<n,dtype=bool)
    duration=time.perf_counter()-begin
    return proposal,ledger.data,status,construction_calls,duration


def audit(proposal,ledger,truth,persistent,cond,seed,repeats,mode):
    oracle=Oracle(truth,persistent,cond,seed+4_001)
    rng=random.Random(seed+5_001)
    unobserved=list(set(range(len(truth)))-set(ledger))
    rng.shuffle(unobserved)
    count=AUDIT//repeats
    if mode=='stratified' and proposal is not None:
        p=[x for x in unobserved if proposal[x]]
        q=[x for x in unobserved if not proposal[x]]
        ids=p[:count//2]+q[:count//2]
        used=set(ids)
        ids += [x for x in unobserved if x not in used][:count-len(ids)]
    else:
        ids=unobserved[:count]
    vals=[majority([oracle(x) for _ in range(repeats)]) for x in ids]
    assert len(set(ids))==count and oracle.calls==AUDIT
    if proposal is None:
        return [-1,False,False,len(ids)]
    mismatch=sum(v is None or bool(v)!=bool(proposal[x]) for x,v in zip(ids,vals,strict=True))
    return [mismatch,mismatch==0,mismatch<=max(1,int(.06*count)),len(ids)]


def save_rows(name, rows):
    data=(json.dumps(rows,separators=(',',':'))+'\n').encode()
    Path(__file__).with_name(name+'.json.gz').write_bytes(gzip.compress(data,mtime=0))


def main():
    rows=[]
    for n in DIMENSIONS:
        for seed in SEEDS:
            for index in range(8):
                for cond in CONDITIONS:
                    base=seed*10_000+n*100+index
                    truth,future,persistent=world(n,cond,base+CONDITIONS.index(cond)*70_000)
                    for method,repeats in ARMS:
                        proposal,ledger,status,calls,sec=propose(n,method,repeats,truth,persistent,cond,base+201)
                        exact=proposal is not None and np.array_equal(proposal,future)
                        preexact=proposal is not None and np.array_equal(proposal,truth)
                        errors=-1 if proposal is None else int(np.count_nonzero(proposal!=future))
                        positive_errors=-1 if proposal is None else int(np.count_nonzero(proposal&~future))
                        count_errors=-1 if proposal is None else sum(bool(v)!=bool(proposal[x]) for x,v in ledger.items())
                        audits={mode:audit(proposal,ledger,truth,persistent,cond,base+301,repeats,mode)
                                for mode in ('uniform','stratified')}
                        rows.append({'n':n,'seed':seed,'index':index,'condition':cond,'method':method,
                                     'repeats':repeats,'status':status,'construction_calls':calls,
                                     'discovery_calls':BUDGET,'distinct_discovery':len(ledger),
                                     'exact_future':bool(exact),'exact_current':bool(preexact),
                                     'errors_future':errors,'false_positive_cells':positive_errors,
                                     'discovery_mismatch':count_errors,'truth_positive':int(truth.sum()),
                                     'audits':audits,'seconds':sec})
            print('complete',n,seed,len(rows),flush=True)
            save_rows('results',rows)
    print('arm worlds',len(rows),flush=True)


if __name__=='__main__':
    main()
