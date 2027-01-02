"""Independent new query-budget and hidden-hole/extra-island panels."""
import random

import numpy as np

from experiments.law_structure_adaptation import run

SEEDS=(18211,18217,18223,18233,18251)


def nested(n,seed,kind):
    r=random.Random(seed)
    a=r.randrange(1<<n)
    s=run.rank_constraints(n,6,r)
    original=np.array([all(((x ^ a)&k).bit_count()%2==0 for k in s[:3])
                       for x in range(1<<n)],dtype=bool)
    if kind=='hole':
        small=np.array([all(((x ^ a)&k).bit_count()%2==0 for k in s)
                        for x in range(1<<n)],dtype=bool)
        return original&~small
    # Translate the rank-6 subspace outside parent patch, with distinct
    # syndrome. The same number of true deviations occur outside instead.
    while True:
        b=r.randrange(1<<n)
        if not original[b]:
            break
    small=np.array([all(((x ^ b)&k).bit_count()%2==0 for k in s)
                    for x in range(1<<n)],dtype=bool)
    assert not (original&small).any()
    return original|small


def main():
    rows=[]
    run.AUDIT=48
    for n, budget in [(10,48),(14,80),(18,128)]:
        run.BUDGET=budget
        for seed in SEEDS:
            for j in range(6):
                base=seed*10_000+n*100+j
                for kind in ('rank2','rank3','hole','island') if n!=18 else ('rank3',):
                    truth=(run.world(n,kind,base)[0] if kind in ('rank2','rank3')
                           else nested(n,base,kind))
                    for method in ('random_omp','syndrome'):
                        proposal,ledger,status,calls,sec=run.propose(n,method,1,truth,set(),kind,base+8_001)
                        exact=proposal is not None and np.array_equal(proposal,truth)
                        audits={mode:run.audit(proposal,ledger,truth,set(),kind,base+6_001,1,mode)
                                for mode in ('uniform','stratified')}
                        rows.append({'n':n,'budget':budget,'seed':seed,'index':j,'kind':kind,
                                     'method':method,'status':status,'construction_calls':calls,
                                     'exact':bool(exact),'audits':audits,'errors':-1 if proposal is None
                                     else int(np.count_nonzero(proposal!=truth)),'seconds':sec})
            print('done',n,seed,len(rows),flush=True)
            run.save_rows('low_budget',rows)


if __name__=='__main__':
    main()
