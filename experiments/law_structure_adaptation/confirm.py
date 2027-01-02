"""Independent confirmation after exploratory early-match change; fixed settings."""

import numpy as np

from experiments.law_structure_adaptation import run
from experiments.law_structure_adaptation.low_budget import nested

SEEDS=(18503,18517,18521)


def main():
    rows=[]
    run.AUDIT=48
    for n,budget in [(10,48),(14,80)]:
        run.BUDGET=budget
        for seed in SEEDS:
            for j in range(12):
                base=seed*10_000+n*100+j
                for kind in ('rank3','hole','island'):
                    truth=(run.world(n,kind,base)[0] if kind=='rank3' else nested(n,base,kind))
                    for method in ('random_omp','syndrome','syndrome_early'):
                        proposal,ledger,status,calls,sec=run.propose(n,method,1,truth,set(),kind,base+8_001)
                        exact=proposal is not None and np.array_equal(proposal,truth)
                        audits={mode:run.audit(proposal,ledger,truth,set(),kind,base+6_001,1,mode)
                                for mode in ('uniform','stratified')}
                        rows.append({'n':n,'budget':budget,'seed':seed,'index':j,'kind':kind,
                                     'method':method,'status':status,'construction_calls':calls,
                                     'exact':bool(exact),'audits':audits,'errors':-1 if proposal is None
                                     else int(np.count_nonzero(proposal!=truth)),'seconds':sec})
            print('done',n,seed,len(rows),flush=True)
            run.save_rows('confirm',rows)


if __name__=='__main__':
    main()
