"""Same budget, pass injection training only, tail supervision held fixed."""
import gzip
import hashlib
import json
import random
import re

import numpy as np
import torch
from torch.nn import functional as F

from experiments.learned_call_event.run import (
    BATCH,
    OUT,
    STEPS,
    TRAIN_SEEDS,
    FactorizedNet,
    batch,
    build,
    complete_labels,
    evaluate,
    metric_loss,
    panel,
    wrap,
)


def add_pass(p,a):
    altered=re.sub(rb'(?m)^([ ]*)def ([a-z]+)\(\):$',lambda m:
                   m.group()+b'\n'+m.group(1)+b'    pass',p)
    ns={'__builtins__':{}}
    # Generated-only sources with harmless pass insertion.
    exec(compile(altered,'<generated-pass-training>','exec'),ns,ns)  # noqa: S102
    assert str(ns['result']).encode()+b'\n'==a
    return altered


def main():
    torch.set_num_threads(1)
    bands=panel()
    rows=[]
    for seed in TRAIN_SEEDS:
        torch.manual_seed(seed)
        rng=random.Random(seed)
        cases=[c for f in ('siblings','dispatch') for c in build(100000+seed,f,200,False)]
        ps=[]
        for i,c in enumerate(cases):
            for p,a in zip(c.quad.prompts,c.quad.answers,strict=True):
                p=wrap(p,a,i+seed*1000) if i%2==0 else p
                ps.append(add_pass(p,a) if i%4<2 else p)
        assert not set(ps).intersection(p for qs in bands.values() for q,_ in qs for p in q.prompts)
        m=FactorizedNet()
        opt=torch.optim.AdamW(m.parameters(),lr=.003)
        exposures=[]
        for step in range(STEPS):
            ids=rng.sample(range(len(ps)),BATCH)
            exposures.append(ids)
            prompts=[ps[i] for i in ids]
            x,mask,y,words=batch(prompts,True)
            y=complete_labels(prompts,words,y,True)
            logits,key=m(x,mask)
            loss=F.cross_entropy(logits.flatten(0,1),y.flatten())+.2*metric_loss(x,y,key)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if (step+1)%80==0:
                print(seed,step+1,float(loss.detach()),flush=True)
        path=OUT/f'pass_{seed}.npz'
        np.savez_compressed(path,**{k:v.detach().numpy() for k,v in m.state_dict().items()})
        rows.append({'seed':seed,'labels':True,'updates':STEPS,'exposures':STEPS*BATCH,
                     'params':sum(p.numel() for p in m.parameters()),
                     'source_sha256':hashlib.sha256(b''.join(ps)).hexdigest(),
                     'schedule_sha256':hashlib.sha256(json.dumps(exposures).encode()).hexdigest(),
                     'source_bytes':sum(map(len,ps)),
                     'weight_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                     'panels':evaluate(m,seed,bands)})
        blob=gzip.compress(json.dumps(rows,separators=(',',':')).encode(),mtime=0)
        (OUT/'pass_evidence.json.gz').write_bytes(blob)
        summary=[{**{k:v for k,v in r.items() if k!='panels'},
                  'panels':{f:{k:v for k,v in p.items() if k not in ('outputs','operands')} for f,p in r['panels'].items()}}
                 for r in rows]
        (OUT/'pass_results.json').write_text(json.dumps({'sha256':hashlib.sha256(blob).hexdigest(),'rows':summary},indent=2)+'\n')


if __name__=='__main__':
    main()
