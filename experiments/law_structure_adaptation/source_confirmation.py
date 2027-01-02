"""Fresh evidence: adaptive confirmation across two sources and hidden patches.

The source IDs are provided and independently generated in some worlds only.
Agreement is not a truth certificate. Two deliberately indistinguishable
worlds (shared source corruption vs actual law change) are paired below.
"""
import hashlib
import json
import random

import numpy as np

from experiments.law_structure_adaptation import run
from experiments.law_structure_adaptation.low_budget import nested

SEEDS=(18311,18313,18329,18341,18353)
CONDITIONS=('clean','hole','island','independent_noise','independent_persistent',
            'shared_persistent','hole_noise','shared_hole_error','late')
POLICIES=('uniform_tolerant','paired_uniform','adaptive_same','adaptive_other',
          'adaptive_stratified')
N=12
BUDGET=96


def make_world(seed,kind):
    rng=random.Random(seed)
    # Same base/hole construction as nested(...), with identical random draw.
    a=rng.randrange(1<<N)
    masks=run.rank_constraints(N,6,rng)
    old=np.array([all(((x^a)&m).bit_count()%2==0 for m in masks[:3])
                  for x in range(1<<N)],bool)
    hole=nested(N,seed,'hole')
    island=nested(N,seed,'island')
    truth=old.copy()
    if kind in ('hole','hole_noise'):
        truth=hole
    elif kind=='island':
        truth=island
    future=hole if kind=='late' else truth
    masks=[]
    if kind in ('independent_persistent','shared_persistent'):
        for _ in range(2):
            masks.append(set(rng.sample(range(1<<N),(1<<N)//10)))
        if kind=='shared_persistent':
            masks[1]=masks[0]
    elif kind=='shared_hole_error':
        # Every possible query returns exactly the 'hole' world answer, but
        # the world itself has NOT changed. Source identity cannot resolve it.
        masks=[set(np.flatnonzero(old^hole).tolist())]*2
    else:
        masks=[set(),set()]
    return old,truth,future,masks


class Sources:
    def __init__(self,truth,masks,kind,seed):
        self.truth=truth
        self.masks=masks
        self.noisy=kind in ('independent_noise','hole_noise')
        self.rng=[random.Random(seed+10),random.Random(seed+20)]
        self.records=[]

    def read(self,channel,x):
        value=bool(self.truth[x])
        if x in self.masks[channel] or self.noisy and self.rng[channel].random()<.1:
            value=not value
        self.records.append((channel,x,int(value)))
        return value


def evaluate(policy,candidate,truth,future,masks,kind,seed,excluded):
    source=Sources(truth,masks,kind,seed+9_101)
    rng=random.Random(seed+8_011)
    domain=list(set(range(1<<N))-excluded)
    rng.shuffle(domain)
    if policy=='adaptive_stratified':
        p=[x for x in domain if candidate[x]]
        q=[x for x in domain if not candidate[x]]
        # Interleave fresh points from each hypothesized region. If one
        # exhausts, complete the other. No labels from the oracle are used.
        domain=[]
        for i in range(max(len(p),len(q))):
            if i<len(p):
                domain.append(p[i])
            if i<len(q):
                domain.append(q[i])
    mismatch=confirmed=unresolved=0
    touched=set()
    if policy=='uniform_tolerant':
        for x in domain[:BUDGET]:
            touched.add(x)
            mismatch+=source.read(0,x)!=candidate[x]
        accepted=mismatch<=12
    elif policy=='paired_uniform':
        for x in domain[:BUDGET//2]:
            touched.add(x)
            a=source.read(0,x)!=candidate[x]
            b=source.read(1,x)!=candidate[x]
            mismatch+=a
            confirmed+=a and b
        accepted=confirmed==0
    else:
        other=0 if policy=='adaptive_same' else 1
        for x in domain:
            if len(source.records)>=BUDGET:
                break
            touched.add(x)
            bad=source.read(0,x)!=candidate[x]
            mismatch+=bad
            if bad:
                if len(source.records)==BUDGET:
                    unresolved+=1
                else:
                    confirmed+=source.read(other,x)!=candidate[x]
        accepted=confirmed==0 and unresolved==0
    assert len(source.records)==BUDGET
    digest=hashlib.sha256(json.dumps(source.records).encode()).hexdigest()
    return {'accepted':bool(accepted), 'candidate_exact_current':bool(np.array_equal(candidate,truth)),
            'candidate_exact_future':bool(np.array_equal(candidate,future)), 'first_mismatches':int(mismatch),
            'confirmed_mismatches':int(confirmed),'unresolved':int(unresolved),'unique_audit_points':len(touched),
            'audit_calls':len(source.records),'transcript_sha256':digest}


def main():
    rows=[]
    run.BUDGET=192
    for seed in SEEDS:
        for i in range(16):
            world_seed=seed*100+i
            old=make_world(world_seed,'clean')[0]
            candidate,ledger,_,_,_=run.propose(N,'syndrome',1,old,set(),'clean',world_seed)
            assert candidate is not None and np.array_equal(candidate,old)
            # Reuse same learned antecedent, different current world/source
            # hypotheses. This is one initial 192-query learning transcript.
            for kind in CONDITIONS:
                _,truth,future,masks=make_world(world_seed,kind)
                for policy in POLICIES:
                    result=evaluate(policy,candidate,truth,future,masks,kind,world_seed,set(ledger))
                    rows.append({'seed':seed,'index':i,'kind':kind,'policy':policy,**result})
        print('complete',seed,len(rows),flush=True)
        run.save_rows('source_confirmation',rows)
    # Opposite ground truth but *identical raw observed source transcripts*.
    groups={(x['seed'],x['index'],x['policy'],x['kind']):x for x in rows}
    for seed in SEEDS:
        for i in range(16):
            for policy in POLICIES:
                a=groups[seed,i,policy,'hole']
                b=groups[seed,i,policy,'shared_hole_error']
                assert a['transcript_sha256']==b['transcript_sha256']
                assert a['accepted']==b['accepted']
                assert a['candidate_exact_current']!=b['candidate_exact_current']
    print('400 identical-transcript, different-world controls passed',flush=True)


if __name__=='__main__':
    main()
