"""Matched byte decoder with latent lexical event channel; supervision training-only."""
import argparse
import hashlib
import io
import json
import math
import random
import sysconfig
import tokenize
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from agi_ai.causal_quad import score
from agi_ai.independent_semantics import _greedy
from agi_ai.sequence_data import TRAIN, SequenceData
from experiments.causal_transfer_state.run import encode
from experiments.continual_execution.run import fresh
from experiments.longer_real_training.run import loss
from experiments.scope_acceptance.fixtures import build
from experiments.unified_sequence.run import TASKS, evaluate

OUT=Path(__file__).parent
SEEDS=(19123,19133)
NCLASS=16


def lexical(raw):
    """Offline CPython lexical spans. First/continuation of 7 token classes."""
    lines=raw.splitlines(keepends=True)
    start=[0]
    for line in lines:
        start.append(start[-1]+len(line))
    target=np.zeros(len(raw),np.int64)
    types={tokenize.NAME:0,tokenize.NUMBER:1,tokenize.STRING:2,
           tokenize.OP:3,tokenize.COMMENT:4,tokenize.INDENT:5,
           tokenize.NEWLINE:6,tokenize.NL:6}
    for tok in tokenize.tokenize(io.BytesIO(raw).readline):
        if tok.type not in types:
            continue
        # Byte offsets rather than Unicode character offsets.
        def offset(rc):
            row,col=rc
            if row>len(lines):
                return len(raw)
            return start[row-1]+len(lines[row-1].decode('utf-8').strip('\ufeff')[:col].encode())
        a,b=offset(tok.start),offset(tok.end)
        if a<b:
            target[a:b]=2+2*types[tok.type]+1
            target[a]=2+2*types[tok.type]
    return target


class EventSequence(nn.Module):
    """All arms same parameters and predicted soft event channel; no runtime label."""
    def __init__(self):
        super().__init__()
        self.base=fresh()
        self.event=nn.Linear(32,NCLASS)
        self.decode_event=nn.Linear(NCLASS,256,bias=False)
        nn.init.zeros_(self.decode_event.weight)

    def forward(self, x, mask=None, auxiliary=False):
        hidden=[]
        def add(_,args,output):
            e=self.event(args[0])
            hidden.append(e)
            return output+self.decode_event(e.softmax(-1))
        handle=self.base.core.decoder.register_forward_hook(add)
        try:
            output=self.base(x,mask)
        finally:
            handle.remove()
        # Aux used for prefix-packed contiguous masks only.
        return (output,hidden[0]) if auxiliary else output


def code_batches(data, seed):
    root=Path(sysconfig.get_path('stdlib'))
    rng=random.Random(seed)
    labels={name:lexical(data.docs[name]) for name in TRAIN}
    def train():
        xs,ys,es=[],[],[]
        for _ in range(4):
            name=rng.choice(TRAIN)
            b=data.docs[name]
            i=rng.randrange(len(b)-128)
            xs.append(list(b[i:i+128]));ys.append(list(b[i+1:i+129]))
            es.append(labels[name][i+1:i+129].tolist())
        return tuple(torch.tensor(v) for v in (xs,ys,es))
    held={}
    grams={v[i:i+32] for name in TRAIN for v in [data.docs[name]] for i in range(len(v)-31)}
    for name in ('textwrap','ast','statistics'):
        raw=(root/(name+'.py')).read_bytes()
        e=lexical(raw)
        starts=[i for i in range(0,len(raw)-128,129)
                if all(raw[j:j+32] not in grams for j in range(i,i+98))]
        selected=random.Random(22211).sample(starts,min(24,len(starts)))
        held[name]=(torch.tensor([list(raw[i:i+128]) for i in selected]),
                    torch.tensor([list(raw[i+1:i+129]) for i in selected]),
                    torch.tensor([e[i+1:i+129].tolist() for i in selected]))
    return train,held


@torch.no_grad()
def assess(model, held, old, panels):
    model.eval()
    codes={}
    for name,(x,y,e) in held.items():
        z,p=model(x,auxiliary=True)
        codes[name]={'bpb':float(F.cross_entropy(z.flatten(0,1),y.flatten()))/math.log(2),
                     'event_correct':int((p.argmax(-1)==e).sum()),'n':int(e.numel())}
    older=evaluate(model,old)
    model.eval()
    new={}
    for name,quads in panels.items():
        outs=[]
        for i in range(0,len(quads),2):
            outs.extend(_greedy(model,[p for q in quads[i:i+2] for p in q.prompts],limit=16))
        rows=[score(q,outs[i*4:i*4+4]) for i,q in enumerate(quads)]
        new[name]={'n':len(outs),'exact':sum(r['exact'] for r in rows),
                   'strict':sum(r['strict'] for r in rows),'outputs':[p.hex() for p in outs]}
    return {'codes':codes,'old':older,'new':new}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--steps',type=int,default=80)
    ap.add_argument('--seed',type=int,choices=SEEDS)
    args=ap.parse_args()
    torch.set_num_threads(1)
    rows=[]
    panels={f:[c.quad for c in build(193001,f,8)] for f in ('siblings','dispatch','shadow','deep')}
    for seed in ([args.seed] if args.seed else SEEDS):
        for arm in ('byte','shuffle','event'):
            data=SequenceData(seed)
            train,held=code_batches(data,seed+18)
            old={t:data.batch(t,split='held',batch_size=16,rng=random.Random(19500+i)) for i,t in enumerate(TASKS)}
            scopes=[c.quad for f in ('siblings','dispatch') for c in build(seed+91000,f,24,False)]
            assert not ({p for q in scopes for p in q.prompts}&{p for qs in panels.values() for q in qs for p in q.prompts})
            rng=random.Random(seed)
            rs={t:random.Random(seed*100+i) for i,t in enumerate(TASKS[1:])}
            # Shuffled labels separate RNG: no input exposure differences.
            shuffle=torch.Generator().manual_seed(seed+919)
            torch.manual_seed(seed)
            model=EventSequence()
            if arm=='byte':
                warm=assess(model,held,old,panels)
            opt=torch.optim.AdamW(model.parameters(),lr=.001)
            digest=hashlib.sha256()
            n_code=n_scope=n_event=0
            for step in range(args.steps):
                x,y,e=train()
                batch=encode(rng.sample(scopes,1))
                replay={t:data.batch(t,batch_size=2,rng=rs[t]) for t in TASKS[1:]}
                for a in (x,y,e,*batch,*(a for b in replay.values() for a in b)):
                    digest.update(a.numpy().tobytes())
                opt.zero_grad(set_to_none=True)
                z,p=model(x,auxiliary=True)
                sx,sy,obs,target=batch
                l=F.cross_entropy(z.flatten(0,1),y.flatten())+F.cross_entropy(model(sx,obs)[target],sy[target])
                l+=.1*sum(loss(model,replay[t]) for t in TASKS[1:])
                # Same event class histogram; shuffled labels remove alignment.
                if arm!='byte':
                    labels=e.flatten()
                    if arm=='shuffle':
                        labels=labels[torch.randperm(len(labels),generator=shuffle)]
                    l+=.3*F.cross_entropy(p.flatten(0,1),labels)
                # No aux labels on scope prompts: pure transfer from real code.
                n_code+=int(y.numel());n_scope+=int(target.sum());n_event+=int(e.numel()) if arm!='byte' else 0
                l.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
                if (step+1)%20==0:
                    print(seed,arm,step+1,float(l.detach()),flush=True)
            final=assess(model,held,old,panels)
            path=OUT/f'{seed}_{arm}.npz'
            np.savez_compressed(path,**{k:v.detach().numpy() for k,v in model.state_dict().items()})
            rows.append({'seed':seed,'arm':arm,'updates':args.steps,'params':sum(p.numel() for p in model.parameters()),
                         'train_sha':digest.hexdigest(),'weight_sha':hashlib.sha256(path.read_bytes()).hexdigest(),
                         'code_targets':n_code,'scope_targets':n_scope,'event_targets':n_event,'warm':warm,'final':final})
            (OUT/f'results_{args.seed or "all"}.json').write_text(json.dumps(rows,indent=2)+'\n')
            print(seed,arm,final['codes'],{k:(v['exact'],v['strict']) for k,v in final['new'].items()},flush=True)


if __name__=='__main__':
    main()
