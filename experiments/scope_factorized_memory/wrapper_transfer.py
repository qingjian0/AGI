"""Matched training augmentation for return-call vs query-role ambiguity."""
import gzip
import hashlib
import json
import random
import re
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.scope_acceptance.fixtures import FAMILIES, SEEDS, build
from experiments.scope_factorized_memory.run import (
    BATCH,
    STEPS,
    TRAIN_SEEDS,
    FactorizedNet,
    batch,
    eval_panel,
    frozen,
    harder,
    metric_loss,
    raw,
)

OUT=Path(__file__).parent


def wrap(prompt,answer,case_id):
    """Offline controlled wrapper, no shadow assignments added."""
    rng=random.Random(case_id+420000)
    name=''.join(rng.choices('abcdefghijklmnopqrstuvwxyz',k=9)).encode()
    assert name not in prompt
    lines=prompt.splitlines()
    m=re.fullmatch(rb'result = ([a-z]+)\(\)',lines[-1])
    assert m
    wrapped=b'def '+name+b'():\n'+b''.join(b'    '+v+b'\n' for v in lines[:-1])
    wrapped+=b'    return '+m.group(1)+b'()\nresult = '+name+b'()\n'
    ns={'__builtins__':{}}
    # Fixed validated generated source and wrapper, no external inputs.
    exec(compile(wrapped,'<generated-wrapper-augmentation>','exec'),ns,ns)  # noqa: S102
    assert str(ns['result']).encode()+b'\n'==answer
    return wrapped


def train(seed):
    torch.manual_seed(seed)
    rng=random.Random(seed)
    traincases=[c for family in ("siblings","dispatch") for c in build(100000+seed,family,200,False)]
    prompts=[]
    for i,c in enumerate(traincases):
        for p,a in zip(c.quad.prompts,c.quad.answers,strict=True):
            prompts.append(wrap(p,a,i+seed*1000) if i%2==0 else p)
    model=FactorizedNet()
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    exposure=[]
    for step in range(STEPS):
        ids=rng.sample(range(len(prompts)),BATCH)
        exposure.append(ids)
        x,mask,y,_=batch([prompts[i] for i in ids],True)
        logits,key=model(x,mask)
        loss=F.cross_entropy(logits.flatten(0,1),y.flatten())+.2*metric_loss(x,y,key)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (step+1)%80==0:
            print(seed,step+1,float(loss.detach()),flush=True)
    path=OUT/f'wrapper_{seed}.npz'
    np.savez_compressed(path,**{k:v.detach().numpy() for k,v in model.state_dict().items()})
    held={f:[raw(c) for s in SEEDS for c in build(s,f)] for f in FAMILIES}
    held['pass_ood']=[harder(c) for s in SEEDS for f in FAMILIES for c in build(s,f,8)]
    assert not set(prompts).intersection(p for cs in held.values() for q,_ in cs for p in q.prompts)
    cell=frozen()
    model.eval()
    panels={}
    for f,cs in held.items():
        panels[f]=eval_panel(model,cell,cs,'factorized')
        print(seed,f,panels[f]['metrics'],flush=True)
    return {'seed':seed,'params':sum(p.numel() for p in model.parameters()),'steps':STEPS,
            'exposures':STEPS*BATCH,'wrapped_training_sources':len(prompts)//2,
            'train_source_sha':hashlib.sha256(b''.join(prompts)).hexdigest(),
            'ordered_indices_sha':hashlib.sha256(json.dumps(exposure).encode()).hexdigest(),
            'weight_sha':hashlib.sha256(path.read_bytes()).hexdigest(),'panels':panels}


def main():
    torch.set_num_threads(1)
    rows=[]
    for seed in TRAIN_SEEDS:
        rows.append(train(seed))
        blob=gzip.compress(json.dumps(rows,separators=(',',':')).encode(),mtime=0)
        (OUT/'wrapper_evidence.json.gz').write_bytes(blob)
        summary=[{**{k:v for k,v in r.items() if k!='panels'},
                  'panels':{n:{k:v for k,v in p.items() if k!='records'} for n,p in r['panels'].items()}} for r in rows]
        (OUT/'wrapper_results.json').write_text(json.dumps({'sha256':hashlib.sha256(blob).hexdigest(),'rows':summary},indent=2)+'\n')


if __name__=='__main__':
    main()
