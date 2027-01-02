"""Fit novel leading formfeed recognition with one effective coordinate."""
import gzip
import hashlib
import json
import random

import numpy as np
import torch
from torch.nn import functional as F

from experiments.learned_frame_boundary.replay import extra
from experiments.learned_frame_boundary.run import (
    OUT,
    TRAIN_SEEDS,
    WIDTH,
    Gate,
    data,
    encode,
    evaluate,
    train_data,
)
from experiments.scope_factorized_memory.run import FactorizedNet, frozen
from experiments.scope_structural_generalization.run import FrameRouter

STEPS=40


def adapt(seed,sparse):
    rng=random.Random(seed+80001)
    g=Gate(True)
    with np.load(OUT/f'{seed}_1.npz') as w:
        g.load_state_dict({k:torch.from_numpy(w[k]) for k in w.files})
    original=g.logits.detach().clone()
    samples=[b'\x0c'+x for x in train_data(seed+80001)]
    opt=torch.optim.AdamW(g.parameters(),lr=.2,weight_decay=0)
    for _ in range(STEPS):
        lines=rng.sample(samples,64)
        x=encode(lines)
        counts=torch.tensor([len(l)-len(l.lstrip(b' \t\f')) for l in lines])
        y=(torch.arange(WIDTH)[None]<counts[:,None]).float()
        out=g(x)
        loss=F.binary_cross_entropy(out.clamp(1e-7,1-1e-7),y,reduction='sum')/(x!=256).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if sparse:
            grad=g.logits.grad[12].clone()
            g.logits.grad.zero_()
            g.logits.grad[12]=grad
        opt.step()
        if sparse:
            with torch.no_grad():
                ff=g.logits[12].clone()
                g.logits.copy_(original)
                g.logits[12]=ff
    unchanged=(g.logits.detach()==original)
    if sparse:
        assert unchanged.sum().item()==256
    file=OUT/f'{seed}_adapt_{int(sparse)}.npz'
    np.savez_compressed(file,**{k:v.detach().numpy() for k,v in g.state_dict().items()})
    return g.eval(), int(unchanged.sum()), hashlib.sha256(file.read_bytes()).hexdigest()




def main():
    torch.set_num_threads(1)
    panels=data()
    panels['formfeed']=extra()['formfeed']
    cell=frozen()
    rows=[]
    for seed in TRAIN_SEEDS:
        lex=FactorizedNet()
        with np.load(OUT.parent/'scope_factorized_memory'/f'wrapper_{seed}.npz') as w:
            lex.load_state_dict({k:torch.from_numpy(w[k]) for k in w.files})
        lex.eval()
        router=FrameRouter(True)
        with np.load(OUT.parent/'scope_structural_generalization'/f'{seed}_1.npz') as w:
            router.load_state_dict({k:torch.from_numpy(w[k]) for k in w.files})
        router.eval()
        for sparse in (False,True):
            gate,unchanged,digest=adapt(seed,sparse)
            res={key:evaluate(gate,lex,router,cell,items) for key,items in panels.items()}
            rows.append({'seed':seed,'sparse':sparse,'updates':STEPS,'unchanged':unchanged,'weight_sha256':digest,'panels':res})
            print(seed,sparse,unchanged,{k:(v['exact'],v['strict'],v['prefix_correct'],v['lines']) for k,v in res.items()},flush=True)
    raw=gzip.compress(json.dumps(rows,separators=(',',':')).encode(),mtime=0)
    (OUT/'adapt_evidence.json.gz').write_bytes(raw)
    for row in rows:
        for val in row['panels'].values():
            val.pop('outputs')
    (OUT/'adapt_results.json').write_text(json.dumps({'rows':rows,'evidence_sha256':hashlib.sha256(raw).hexdigest()},indent=2)+'\n')


if __name__=='__main__':
    main()
