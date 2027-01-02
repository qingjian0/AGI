"""Learn a raw-byte prefix gate and compare to an equal-parameter bag gate."""
import gzip
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from agi_ai.causal_quad import Quad, score
from experiments.scope_acceptance.fixtures import FAMILIES, SEEDS, build
from experiments.scope_factorized_memory.run import FactorizedNet, batch, frozen
from experiments.scope_learned_chain.run import compile_events, flat, result_pair
from experiments.scope_structural_generalization.run import FrameRouter

OUT = Path(__file__).parent
TRAIN_SEEDS = (1823, 1831)
STEPS = 300
WIDTH = 128


def transform(p, style):
    """Offline fixture-only whitespace reformatting, no inference use."""
    lines = []
    for line in p.splitlines():
        n = len(line)-len(line.lstrip(b' '))
        assert n % 4 == 0
        depth = n//4
        if style == 'tabs':
            leading = b'\t'*depth
        elif style == 'variable':
            leading = b' '*sum((2, 5, 3, 7, 2, 4)[:depth])
        else:
            leading = b' '*(int(style)*depth)
        lines.append(leading+line[n:])
    return b'\n'.join(lines)+b'\n'


def encode(lines):
    if any(not l or len(l) > WIDTH for l in lines):
        raise ValueError('unsupported line size')
    x = torch.full((len(lines), WIDTH), 256, dtype=torch.long)
    for i,l in enumerate(lines):
        x[i,:len(l)] = torch.tensor(list(l))
    return x


class Gate(nn.Module):
    def __init__(self, prefix):
        super().__init__()
        self.prefix = prefix
        self.logits = nn.Parameter(torch.randn(257)*.05)

    def forward(self, x, hard=False):
        a = self.logits[x].sigmoid()
        if hard:
            a = (a >= .5).float()
        a = a*(x!=256)
        return a.cumprod(-1) if self.prefix else a


def train_data(seed):
    lines = []
    for family in ('siblings','dispatch'):
        for case in build(seed+90000, family, 24, False):
            for p in case.quad.prompts:
                for style in ('1','4','tabs'):
                    lines.extend(transform(p,style).splitlines())
    return list(dict.fromkeys(lines))


def train(seed, prefix):
    rng = random.Random(seed)
    torch.manual_seed(seed)
    lines = train_data(seed)
    model = Gate(prefix)
    opt = torch.optim.AdamW(model.parameters(),lr=.1)
    for step in range(STEPS):
        samples = rng.sample(lines,64)
        x = encode(samples)
        counts = torch.tensor([len(l)-len(l.lstrip(b' \t\f')) for l in samples])
        y = (torch.arange(WIDTH)[None] < counts[:,None]).float()
        # Soft prefix masks trained against offline membership labels only.
        out = model(x)
        loss = F.binary_cross_entropy(out.clamp(1e-7,1-1e-7),y,reduction='sum')/(x!=256).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    path = OUT/f'{seed}_{int(prefix)}.npz'
    np.savez_compressed(path, **{k:v.detach().numpy() for k,v in model.state_dict().items()})
    return model.eval(), {'seed': seed,'prefix':prefix,'updates':STEPS,
        'exposures':STEPS*64,'params':257,'train_unique_lines':len(lines),
        'train_sha256':hashlib.sha256(b'\0'.join(lines)).hexdigest(),
        'weight_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}


def canonical(p, gate, stack=False):
    """Rank predicted line prefix counts; retain explicit stack/lexical parser."""
    lines=p.splitlines()
    if gate is None:
        counts=[len(l)-len(l.lstrip(b' \t\f')) for l in lines]
    else:
        counts=gate(encode(lines),hard=True).sum(-1).long().tolist()
    if stack:
        active=[]
        depths=[]
        for n in counts:
            if not active or n>active[-1]:
                active.append(n)
            elif n<active[-1]:
                while active and n<active[-1]:
                    active.pop()
                if not active or n!=active[-1]:
                    return p  # malformed learned boundary, no silent correction
            depths.append(len(active)-1)
    else:
        ranks={v:i for i,v in enumerate(sorted(set(counts)))}
        depths=[ranks[n] for n in counts]
    return b'\n'.join(b' '*4*d+l[n:] for l,n,d in zip(lines,counts,depths,strict=True))+b'\n'


def data():
    panels={}
    for style in ('2','7','tabs','variable'):
        cases=[]
        for f in FAMILIES:
            for s in SEEDS:
                for c in build(s+50000,f,8):
                    q=Quad(tuple(transform(p,style) for p in c.quad.prompts),c.quad.answers)
                    for p,y in zip(q.prompts,q.answers,strict=True):
                        ns={'__builtins__':{}}
                        # Only the generated fixture transformed above; no arbitrary input.
                        exec(compile(p,'<generated-indent>','exec'),ns,ns)  # noqa: S102
                        assert str(ns['result']).encode()+b'\n'==y
                    cases.append((q,c.operands))
        panels[style]=cases
    return panels


@torch.no_grad()
def evaluate(gate, lex, router, arith, cases, direct=False, stack=False):
    prompts=[p for q,_ in cases for p in q.prompts]
    gold=[a for _,ps in cases for a in ps]
    canonicalized=[p if direct else canonical(p,gate,stack=stack) for p in prompts]
    prefix_correct=0
    lines_total=0
    for p in prompts:
        lines=p.splitlines()
        true=[len(l)-len(l.lstrip(b' \t\f')) for l in lines]
        pred=true if gate is None else gate(encode(lines),hard=True).sum(-1).long().tolist()
        prefix_correct += sum(a==b for a,b in zip(true,pred,strict=True))
        lines_total += len(true)
    pairs=[]
    for j in range(0,len(prompts),32):
        data=canonicalized[j:j+32]
        x,mask,_,words=batch(data)
        roles,keys=lex(x,mask)
        for p,w,r,k in zip(data,words,roles,keys,strict=True):
            try:
                pkt=compile_events(p,w,r[:len(w)].argmax(-1).tolist(),k[:len(w)],tail_call=True)
                pair=result_pair(pkt,router,True)
            except (ValueError, AssertionError, StopIteration, KeyError, IndexError):
                pair=None
            pairs.append(pair)
    outputs=arith.generate([flat(p) for p in pairs],limit=16)
    sc=[score(q,outputs[4*i:4*i+4]) for i,(q,_) in enumerate(cases)]
    return {'prompts':len(prompts),'quads':len(cases),'exact':sum(s['exact'] for s in sc),
            'strict':sum(s['strict'] for s in sc),'pair_exact':sum(a==g for a,g in zip(pairs,gold,strict=True)),
            'prefix_correct':prefix_correct,'lines':lines_total,'outputs':[v.decode() for v in outputs]}


def main():
    torch.set_num_threads(1)
    panels=data()
    a=frozen()
    result=[]
    for seed in TRAIN_SEEDS:
        lex=FactorizedNet()
        with np.load(OUT.parent/'scope_factorized_memory'/f'wrapper_{seed}.npz') as w:
            lex.load_state_dict({k:torch.from_numpy(w[k]) for k in w.files})
        lex.eval()
        router=FrameRouter(True)
        with np.load(OUT.parent/'scope_structural_generalization'/f'{seed}_1.npz') as w:
            router.load_state_dict({k:torch.from_numpy(w[k]) for k in w.files})
        router.eval()
        for prefix in (False,True):
            gate,info=train(seed,prefix)
            info['panels']={s:evaluate(gate,lex,router,a,rows) for s,rows in panels.items()}
            result.append(info)
            print(seed,prefix,{s:(r['prefix_correct'],r['lines'],r['exact'],r['strict']) for s,r in info['panels'].items()},flush=True)
        for mode in ('oracle_prefix','original'):
            rec={'seed':seed,'mode':mode,'updates':0,'panels':{s:evaluate(None,lex,router,a,rows,direct=mode=='original') for s,rows in panels.items()}}
            result.append(rec)
            print(seed,mode,{s:(r['exact'],r['strict']) for s,r in rec['panels'].items()},flush=True)
    raw=gzip.compress(json.dumps(result,separators=(',',':')).encode(),mtime=0)
    (OUT/'evidence.json.gz').write_bytes(raw)
    for r in result:
        for p in r['panels'].values():
            p.pop('outputs')
    (OUT/'results.json').write_text(json.dumps({'rows':result,'evidence_sha256':hashlib.sha256(raw).hexdigest()},indent=2)+'\n')


if __name__=='__main__':
    main()
