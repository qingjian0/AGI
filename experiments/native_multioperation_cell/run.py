"""Matched shared arithmetic transition; train from two-digit final answers only."""
import gzip
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

from agi_ai.causal_computation import digit_tensor
from agi_ai.causal_quad import Quad, score
from agi_ai.native_multioperation import SharedDecimalCell, parse

ROOT = Path(__file__).parent
SEEDS = (18101, 18121, 18133)
STEPS = 800
BATCH = 128
CAP = 80
WIDTHS = (2, 4, 16, 64)
MODES = ("anchored", "reset", "random")


def value(a, b, op):
    return a-b if op else a+b


def raw(a, b, op):
    return f'a={a}\nb={b}\na{"-" if op else "+"}b => '.encode()


def truth(a, b, op):
    return f'{value(a,b,op)}\n'.encode()


def held(a, b):
    a, b = sorted((a,b))
    return (a*37+b*71)%5 == 0


def training(seed):
    r = random.Random(seed)
    stream = []
    for _ in range(STEPS):
        batch = []
        for i in range(BATCH):
            while True:
                a, b = r.randrange(100), r.randrange(100)
                if not held(a,b):
                    break
            batch.append((a,b,i%2))
        stream.append(batch)
    return stream


def labels(batch):
    # Only final signed answer, encoded into low decimal digits and overflow.
    doubled = batch + [(b,a,op) for a,b,op in batch]
    y = [value(a,b,op) for a,b,op in doubled]
    digit = torch.tensor([[x%10,(x//10)%10] for x in y])
    signs = torch.tensor([int(x<0) for x in y])
    lead = torch.tensor([int(x>=100) for x in y])
    return digit,signs,lead


def eval_quad(r, width, op, count=48):
    cases = []
    attempts = 0
    while len(cases) < count:
        attempts += 1
        if attempts > 100000:
            raise RuntimeError("infeasible quad")
        alphabet = r.sample('0123456789',5)
        if not any(ch!='0' for ch in alphabet):
            continue
        vals = [
            int(r.choice([ch for ch in alphabet if ch!='0']) +
                ''.join(r.choices(alphabet,k=width-1))) for _ in range(5)]
        if len(set(vals)) != 5:
            continue
        a,b,u,_v,_w = vals
        if width==2 and not (held(a,b) and held(u,b)):
            continue
        if value(a,b,op)==value(u,b,op):
            continue
        order = r.sample(range(5),5)
        keys = ("left","right","spare","junk","noise")
        prompts,answers = [],[]
        for causal,nuisance in ((False,False),(True,False),(False,True),(True,True)):
            curr = vals.copy()
            if causal:
                curr[0],curr[2] = curr[2],curr[0]
            if nuisance:
                curr[3],curr[4] = curr[4],curr[3]
            prompt = ''.join(f'{keys[j]} = {curr[j]}\n' for j in order)
            prompt += f'left {"-" if op else "+"} right => '
            prompts.append(prompt.encode())
            answers.append(truth(curr[0],curr[1],op))
        if not all(set(ans)&(set(b'0123456789')-set(p))
                   for ans,p in zip(answers,prompts,strict=True)):
            continue
        cases.append(Quad(tuple(prompts),tuple(answers)))
    return cases


def panel():
    out = {}
    for width in WIDTHS:
        for op in (0,1):
            r = random.Random(901+width*21+op)
            out[f'{width}/{op}'] = eval_quad(r,width,op)
    return out


def stress():
    r = random.Random(55611)
    cases = []
    for width in (2,4,16,64):
        for op in (0,1):
            max_ = 10**width-1
            rows = [(0,0),(max_,1),(1,max_),(max_,max_),(10**(width-1),1),
                    (1,10**(width-1)),(max_,0),(0,max_),(10**(width-1),max_)]
            rows.extend((r.randrange(max_),r.randrange(max_)) for _ in range(45))
            cases.extend((a,b,op,width) for a,b in rows if width!=2 or held(a,b))
    return cases


def trajectories():
    r = random.Random(4773)
    for depth in (1,8,32,64):
        for _ in range(12):
            start = r.randrange(10**12,10**14)
            curr = start
            steps = []
            for _ in range(depth):
                op = r.randrange(2)
                b = r.randrange(1, min(curr+1,10**12)) if op and curr else r.randrange(10**12)
                if op and b>curr:
                    b=curr
                curr=value(curr,b,op)
                steps.append((op,b,curr))
            yield start,steps


@torch.no_grad()
def evaluate(m, panels, stress_cases, worlds):
    results = {}
    evidence = {}
    for k,qs in panels.items():
        prompts=[p for q in qs for p in q.prompts]
        outputs=m.generate(prompts,limit=CAP)
        records=[score(q,outputs[i*4:i*4+4],max_bytes=CAP) for i,q in enumerate(qs)]
        results[k]={"n":len(prompts),"quads":len(qs),"exact":sum(x["exact"] for x in records),
                    "strict":sum(x["strict"] for x in records)}
        evidence[k]=[o.hex() for o in outputs]
    groups = {}
    for a,b,op,w in stress_cases:
        groups.setdefault((w,op),[]).append((a,b))
    for (w,op),pairs in groups.items():
        pred=m.generate([raw(a,b,op) for a,b in pairs],limit=CAP)
        results[f'stress/{w}/{op}']={"n":len(pred),"exact":sum(
            p==truth(a,b,op) for p,(a,b) in zip(pred,pairs,strict=True))}
        evidence[f'stress/{w}/{op}'] = [p.hex() for p in pred]
    # Actual autoregressive composition, no oracle resetting.
    for depth in (1,8,32,64):
        selected=[(a,steps) for a,steps in worlds if len(steps)==depth]
        current=[str(a).encode() for a,_ in selected]
        ok=[True]*len(selected)
        for t in range(depth):
            prompts=[b'a='+a+f'\nb={steps[t][1]}\na{"-" if steps[t][0] else "+"}b => '.encode()
                     for a,(_,steps) in zip(current,selected,strict=True)]
            outputs=m.generate(prompts,limit=CAP)
            for i,(out,(_,steps)) in enumerate(zip(outputs,selected,strict=True)):
                ok[i]&=out==f'{steps[t][2]}\n'.encode()
                current[i]=out[:-1] if out.endswith(b'\n') and out[:-1].isdigit() else b'?'
        results[f'chain/{depth}']={"n":len(selected),"exact":sum(ok)}
        evidence[f'chain/{depth}']=[x.hex() for x in current]
    return results,evidence


def main():
    torch.set_num_threads(1)
    ps,ss,ws=panel(),stress(),list(trajectories())
    allrows=[]
    rawrows=[]
    # Exact CPython arithmetic/parser ceiling, independent of learned transition.
    for qs in ps.values():
        for q in qs:
            for p,y in zip(q.prompts,q.answers,strict=True):
                pair,op=parse(p)
                assert truth(int(pair[0]),int(pair[1]),op)==y
    for seed in SEEDS:
        stream=training(seed)
        datahash=hashlib.sha256(json.dumps(stream).encode()).hexdigest()
        for mode in MODES:
            torch.manual_seed(seed)
            m=SharedDecimalCell(recurrent=mode!="reset",anchored=mode!="random")
            opt=torch.optim.AdamW(m.parameters(),lr=.04)
            for step,batch in enumerate(stream,1):
                digits=digit_tensor([(str(a).encode(),str(b).encode()) for a,b,_ in batch],width=2)
                ops=torch.tensor([o for _,_,o in batch])
                y,s,l=labels(batch)
                loss=m.objective(digits,ops,y,s,l)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                if step%200==0:
                    print(seed,mode,step,float(loss.detach()),flush=True)
            p=ROOT/f'{seed}_{mode}.npz'
            np.savez_compressed(p,**{k:v.detach().numpy() for k,v in m.state_dict().items()})
            results,evidence=evaluate(m,ps,ss,ws)
            row={"seed":seed,"mode":mode,"steps":STEPS,"params":sum(v.numel() for v in m.parameters()),
                 "training_pairs":STEPS*BATCH,"data_sha256":datahash,
                 "weights_sha256":hashlib.sha256(p.read_bytes()).hexdigest(),
                 "coordinates":m.coordinates.argmax(-1).tolist(),
                 "initial":m.initial.argmax(-1).tolist(),"results":results}
            allrows.append(row)
            rawrows.append(evidence)
            print(seed,mode,results,flush=True)
            (ROOT/'results.json').write_text(json.dumps(allrows,indent=2)+'\n')
            (ROOT/'evidence.json.gz').write_bytes(gzip.compress(json.dumps(rawrows).encode(),mtime=0))
    assert all(len({r['params'] for r in allrows})==1 for _ in [0])


if __name__=='__main__':
    main()
