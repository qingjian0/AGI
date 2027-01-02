"""Frozen lexical-role and geometry ablations, no additional optimizer steps."""
import gzip
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn

from agi_ai.causal_quad import Quad
from experiments.scope_acceptance.fixtures import FAMILIES, SEEDS, build
from experiments.scope_factorized_memory.run import (
    TRAIN_SEEDS,
    FactorizedNet,
    batch,
    eval_panel,
    frozen,
    raw,
)

OUT=Path(__file__).parent


class SwapKey(nn.Module):
    def __init__(self,trained,random_model):
        super().__init__()
        self.trained=trained
        self.random=random_model

    def forward(self,x,mask):
        roles,_=self.trained(x,mask)
        _,key=self.random(x,mask)
        return roles,key


def near(case):
    names=sorted(set(re.findall(rb'\b[a-z]+\b',case.quad.prompts[0]))-{b'def',b'nonlocal',b'return',b'result'})
    mapping={n:b'zzzzzz'+bytes([97+i]) for i,n in enumerate(names)}
    prompts=tuple(re.sub(rb'\b[a-z]+\b',lambda m:mapping.get(m.group(),m.group()),p) for p in case.quad.prompts)
    for p,y in zip(prompts,case.quad.answers,strict=True):
        ns={'__builtins__':{}}
        # Fixed generated and renamed fixtures only.
        exec(compile(p,'<generated-near-names>','exec'),ns,ns)  # noqa: S102
        assert str(ns['result']).encode()+b'\n'==y
    return Quad(prompts,case.quad.answers),case.operands


@torch.no_grad()
def role_audit(model,cases):
    counts=Counter()
    prompts=[p for q,_ in cases for p in q.prompts]
    for i in range(0,len(prompts),64):
        x,mask,y,_=batch(prompts[i:i+64],True)
        pred=model(x,mask)[0].argmax(-1)
        for role in range(8):
            counts[f'gold_{role}']+=int((y==role).sum())
            counts[f'correct_{role}']+=int(((y==role)&(pred==y)).sum())
            counts[f'pred_{role}']+=int(((pred==role)&mask).sum())
    return dict(counts)


def main():
    torch.set_num_threads(1)
    panels={f:[raw(c) for s in SEEDS for c in build(s,f)] for f in FAMILIES}
    panels['near_names']=[near(c) for s in SEEDS for f in FAMILIES[:3] for c in build(s,f,12)]
    results=[]
    standard=json.loads(gzip.decompress((OUT/'evidence.json.gz').read_bytes()))
    for seed in TRAIN_SEEDS:
        torch.manual_seed(seed)
        random_model=FactorizedNet().eval()
        model=FactorizedNet()
        with np.load(OUT/f'{seed}.npz') as w:
            model.load_state_dict({k:torch.from_numpy(w[k]) for k in w.files})
        model.eval()
        cell=frozen()
        row={'seed':seed,'panels':{}}
        for name,cases in panels.items():
            real=eval_panel(model,cell,cases,'factorized')
            random=eval_panel(SwapKey(model,random_model),cell,cases,'factorized')
            if name in FAMILIES:
                previous=next(r for r in standard if r['seed']==seed)['panels'][name]['factorized']
                assert real==previous
            row['panels'][name]={'trained':real,'random_key':random,'roles':role_audit(model,cases)}
            print(seed,name,real['metrics']['exact'],random['metrics']['exact'],
                  real['metrics']['strict'],random['metrics']['strict'],flush=True)
        results.append(row)
    blob=gzip.compress(json.dumps(results,separators=(',',':')).encode(),mtime=0)
    (OUT/'audit_evidence.json.gz').write_bytes(blob)
    summary=[{'seed':r['seed'],'panels':{n:{'trained':p['trained']['metrics'],'random_key':p['random_key']['metrics'],
                                         'roles':p['roles']} for n,p in r['panels'].items()}} for r in results]
    (OUT/'audit.json').write_text(json.dumps({'sha256':hashlib.sha256(blob).hexdigest(),'rows':summary},indent=2)+'\n')


if __name__=='__main__':
    main()
