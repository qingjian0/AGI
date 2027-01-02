"""Same low-budget worlds: first syndrome match vs contradiction-aware full search."""

import numpy as np

from experiments.law_structure_adaptation import run
from experiments.law_structure_adaptation.low_budget import SEEDS, nested


def main():
    rows=[]
    run.AUDIT=48
    for n,budget in [(10,48),(14,80),(18,128)]:
        run.BUDGET=budget
        for seed in SEEDS:
            for j in range(6):
                base=seed*10_000+n*100+j
                for kind in ('rank2','rank3','hole','island') if n!=18 else ('rank3',):
                    truth=(run.world(n,kind,base)[0] if kind in ('rank2','rank3')
                           else nested(n,base,kind))
                    proposal,ledger,status,calls,sec=run.propose(n,'syndrome_early',1,truth,set(),kind,base+8_001)
                    exact=proposal is not None and np.array_equal(proposal,truth)
                    audits={mode:run.audit(proposal,ledger,truth,set(),kind,base+6_001,1,mode)
                            for mode in ('uniform','stratified')}
                    rows.append({'n':n,'budget':budget,'seed':seed,'index':j,'kind':kind,
                                 'method':'syndrome_early','status':status,'construction_calls':calls,
                                 'exact':bool(exact),'audits':audits,'errors':-1 if proposal is None
                                 else int(np.count_nonzero(proposal!=truth)),'seconds':sec})
            print('done',n,seed,len(rows),flush=True)
            run.save_rows('early_exit',rows)


if __name__=='__main__':
    main()
