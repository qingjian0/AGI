"""Re-evaluate all saved weights and audit learned role coordinates."""
import gzip
import hashlib
import json

import numpy as np
import torch

from agi_ai.native_multioperation import SharedDecimalCell, parse
from experiments.native_multioperation_cell.run import (
    CAP,
    ROOT,
    evaluate,
    panel,
    raw,
    stress,
    trajectories,
    truth,
)


def main():
    torch.set_num_threads(1)
    ps, ss, ws=panel(),stress(),list(trajectories())
    verified=[]
    for summary, logname in (('results.json','evidence.json.gz'),
                             ('transfer.json','transfer_evidence.json.gz'),
                             ('novel.json','novel_evidence.json.gz')):
        rows=json.loads((ROOT/summary).read_text())
        with gzip.open(ROOT/logname,'rt') as f:
            prev=json.load(f)
        for row,evidence in zip(rows,prev,strict=True):
            p=ROOT/f'{row["seed"]}_{row["mode"]}.npz'
            assert row.get("weights_sha256",row.get("weight_sha256"))==hashlib.sha256(p.read_bytes()).hexdigest()
            m=SharedDecimalCell(recurrent=row["mode"]!="reset")
            with np.load(p) as w:
                m.load_state_dict({k:torch.from_numpy(w[k]) for k in w.files})
            results, new=evaluate(m,ps,ss,ws)
            assert results==row['results'] and new==evidence
            kernel=m.kernel.detach().argmax(-1)
            match=sum(int(kernel[a,b,s])==((a+b+s)%10)*2+(a+b+s)//10
                      for a in range(10) for b in range(10) for s in range(2))
            stats={"seed":row['seed'],"mode":row['mode'],"kernel_exact_of_200":match}
            if row["mode"]=="anchored":
                # Intervention changes only glyph-coordinate routing, not shared kernel.
                with torch.no_grad():
                    for p_ in (m.coordinates,m.initial,m.sign,m.leading):
                        p_.copy_(p_.flip(0))
                prompts=[p for qs in ps.values() for q in qs for p in q.prompts]
                swapped=[truth(int(pair[0]),int(pair[1]),1-op) for p in prompts
                         for pair,op in [parse(p)]]
                outputs=m.generate(prompts,limit=CAP)
                stats["swapped_route_exact"]=sum(a==b for a,b in zip(swapped,outputs,strict=True))
                stats["swap_n"]=len(outputs)
            verified.append(stats)
            print(stats)
    # Ensure actual exact parser ceiling on stress cases as well.
    for a,b,op,_ in ss:
        pair,g=parse(raw(a,b,op))
        assert truth(int(pair[0]),int(pair[1]),g)==truth(a,b,op)
    (ROOT/'verify.json').write_text(json.dumps(verified,indent=2)+'\n')


if __name__=='__main__':
    main()
