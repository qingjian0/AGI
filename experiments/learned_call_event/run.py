"""Learn previously omitted tail-call event labels; no inference-time tail matcher."""
import gzip
import hashlib
import json
import random
import re
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from agi_ai.causal_quad import Quad, score
from experiments.scope_acceptance.fixtures import FAMILIES, SEEDS, build
from experiments.scope_factorized_memory.run import (
    BATCH,
    TRAIN_SEEDS,
    FactorizedNet,
    batch,
    frozen,
    harder,
    metric_loss,
    raw,
)
from experiments.scope_factorized_memory.wrapper_transfer import wrap
from experiments.scope_learned_chain.run import diagnostics, flat, result_pair
from experiments.scope_structural_generalization.run import FrameRouter

OUT = Path(__file__).parent
STEPS = 240


def complete_labels(prompts, words, y, enabled):
    """Offline supervision only. Test/inference never calls this function."""
    if enabled:
        for i,(p,ws) in enumerate(zip(prompts,words,strict=True)):
            spans = {m.span(1) for m in re.finditer(rb'(?m)^[ ]*return ([a-z]+)\(\)$',p)}
            for j,w in enumerate(ws):
                if w.span() in spans:
                    y[i,j]=3
    return y


def transform(case, mode):
    q, pairs = raw(case)
    if mode=='space':
        prompts=tuple(re.sub(rb'(?m)^( +return [a-z]+)\(\)$',rb'\1 ( )', p) for p in q.prompts)
    elif mode=='nested':
        prompts=tuple(wrap(p,a,810010+case.index) for p,a in zip(q.prompts,q.answers,strict=True))
    else:
        raise ValueError("unknown stress")
    for p,a in zip(prompts,q.answers,strict=True):
        ns={'__builtins__':{}}
        # Validated generator sources plus fixed formatting changes only.
        exec(compile(p,'<generated-call-stress>','exec'),ns,ns)  # noqa: S102
        assert str(ns['result']).encode()+b'\n'==a
    return Quad(prompts,q.answers),pairs


def panel():
    bands={f:[raw(c) for s in SEEDS for c in build(s,f)] for f in FAMILIES}
    bands['pass_ood']=[harder(c) for s in SEEDS for f in FAMILIES for c in build(s,f,8)]
    # Fresh generator seeds, untrained formats/nesting, same noncopy selection.
    bands['space_tail']=[transform(c,'space') for s in (8101,8107) for c in build(s,'shadow',16)]
    bands['nested_tail']=[transform(c,'nested') for s in (8111,8117) for c in build(s,'shadow',16)]
    return bands


@torch.no_grad()
def evaluate(model,seed,bands):
    fr=FrameRouter(True)
    with np.load(OUT.parent/'scope_structural_generalization'/f'{seed}_1.npz') as w:
        fr.load_state_dict({k:torch.from_numpy(w[k]) for k in w.files})
    cell=frozen()
    model.eval()
    result={}
    for name,cases in bands.items():
        prompts=[p for q,_ in cases for p in q.prompts]
        gold=[x for _,pairs in cases for x in pairs]
        packets=[]
        errors={}
        for i in range(0,len(prompts),32):
            data=prompts[i:i+32]
            x,mask,_,words=batch(data)
            logits,key=model(x,mask)
            pp,ee=diagnostics(data,words,logits,key,tail_call=False)
            packets.extend(pp)
            for k,v in ee.items():
                errors[k]=errors.get(k,0)+v
        pairs=[]
        for p in packets:
            try:
                pairs.append(None if p is None else result_pair(p,fr,True))
            except (AssertionError,StopIteration,KeyError,IndexError):
                pairs.append(None)
        outputs=cell.generate([flat(p) for p in pairs],limit=16)
        ss=[score(q,outputs[4*i:4*i+4]) for i,(q,_) in enumerate(cases)]
        result[name]={'n':len(prompts),'quads':len(cases),
                      'exact':sum(s['exact'] for s in ss),'strict':sum(s['strict'] for s in ss),
                      'pair_exact':sum(p==g for p,g in zip(pairs,gold,strict=True)),
                      'compiled':sum(p is not None for p in packets),'errors':errors,
                      'outputs':[o.decode() for o in outputs],'operands':pairs}
        print(seed,name,result[name]['exact'],result[name]['strict'],flush=True)
    return result


def train(seed,enabled,bands):
    torch.manual_seed(seed)
    rng=random.Random(seed)
    cases=[c for family in ('siblings','dispatch') for c in build(100000+seed,family,200,False)]
    prompts=[]
    for i,c in enumerate(cases):
        for p,a in zip(c.quad.prompts,c.quad.answers,strict=True):
            # Matched prior wrapper augmentation, no shadow assignments or held forms.
            prompts.append(wrap(p,a,i+seed*1000) if i%2==0 else p)
    assert not set(prompts).intersection(p for cases_ in bands.values() for q,_ in cases_ for p in q.prompts)
    model=FactorizedNet()
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    exposure=[]
    for step in range(STEPS):
        ids=rng.sample(range(len(prompts)),BATCH)
        exposure.append(ids)
        ps=[prompts[i] for i in ids]
        x,mask,y,words=batch(ps,True)
        y=complete_labels(ps,words,y,enabled)
        logits,key=model(x,mask)
        loss=F.cross_entropy(logits.flatten(0,1),y.flatten())+.2*metric_loss(x,y,key)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (step+1)%80==0:
            print(seed,enabled,step+1,float(loss.detach()),flush=True)
    path=OUT/f'{seed}_{int(enabled)}.npz'
    np.savez_compressed(path,**{k:v.detach().numpy() for k,v in model.state_dict().items()})
    return {'seed':seed,'labels':enabled,'params':sum(p.numel() for p in model.parameters()),
            'updates':STEPS,'exposures':STEPS*BATCH,
            'source_sha256':hashlib.sha256(b''.join(prompts)).hexdigest(),
            'schedule_sha256':hashlib.sha256(json.dumps(exposure).encode()).hexdigest(),
            'weight_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'panels':evaluate(model,seed,bands)}


def main():
    torch.set_num_threads(1)
    bands=panel()
    rows=[]
    for seed in TRAIN_SEEDS:
        for enabled in (False,True):
            rows.append(train(seed,enabled,bands))
            blob=gzip.compress(json.dumps(rows,separators=(',',':')).encode(),mtime=0)
            (OUT/'evidence.json.gz').write_bytes(blob)
            summary=[{**{k:v for k,v in r.items() if k!='panels'},
                      'panels':{f:{k:v for k,v in p.items() if k not in ('outputs','operands')} for f,p in r['panels'].items()}}
                     for r in rows]
            (OUT/'results.json').write_text(json.dumps({'sha256':hashlib.sha256(blob).hexdigest(),'rows':summary},indent=2)+'\n')


if __name__=='__main__':
    main()
