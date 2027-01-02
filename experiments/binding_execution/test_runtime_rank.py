"""Replay saved weights and test generated counterfactuals at unseen distances."""
import json
import random

import numpy as np

from . import runtime_rank as rr
from .byte_rank import execute
from .run import Quad, score, signed_cell


def generate(size,n=128):
    rng=random.Random(7861+size)
    rows=[]
    quads=[]
    for i in range(n):
        names=['slot_a','slot_c','slot_e','slot_i']
        rng.shuffle(names)
        x,y,u,v=names
        keys=[x,y]+rng.choices([u,v],k=size-4)+[u,v]
        a,b,c,d=rng.sample(range(11,99),4)
        vals=[a,b]+rng.choices(range(11,99),k=size-4)+[c,d]
        prompts=[]
        answers=[]
        for causal,noise in [(0,0),(1,0),(0,1),(1,1)]:
            numbers=vals.copy()
            if causal: numbers[:2]=[b,a]
            if noise: numbers[-2:]=[d,c]
            expr=f'{x}*{x}+{y}' if i%2 else f'{x}-{y}'
            prompts.append((''.join(f'{k}={z}\n' for k,z in zip(keys,numbers))+expr).encode())
            first,second=numbers[:2]
            value=first**2+second if i%2 else first-second
            answers.append(f'{value}\n'.encode())
        quads.append(Quad(tuple(prompts),tuple(answers)))
        for j,q in enumerate((x,y)):
            rows.append((q,tuple((k,0) for k in reversed(keys)),0,size-1-j))
    return rr.encode(rows),quads


def audit():
    models={k:list(map(np.asarray,v)) for k,v in json.loads((rr.ROOT/'runtime_weights.json').read_text()).items()}
    rr.data()
    result=json.loads((rr.ROOT/'runtime_rank.json').read_text())
    assert result['info']==rr.INFO
    for row in result['runs']:
        if row['seed']==4501:
            assert rr.evaluate(models[row['mode']],row['mode'])==row['scores']
    report={}
    table=signed_cell()
    for n in (16,64,256,1024):
        (x,y),quads=generate(n)
        stats={}
        for mode,p in dict(models,bounded=models["margin"],explicit=None).items():
            features=x
            if mode=='bounded':
                features=x.copy()
                # Compress the whole clock monotonically into its trained range.
                features[:,:,8]*=min(1,np.log(65)/np.log(n))
            indices=(rr.pointer(features,p) if p else (x[:,:,:8].sum(2)==0).argmax(1))
            passed=0
            for i,q in enumerate(quads):
                pred=[]
                for prompt in q.prompts:
                    values=[int(line.split(b'=')[1]) for line in prompt.splitlines()[:-1]][::-1]
                    pred.append(execute(values,indices[2*i:2*i+2],i%2,table))
                passed+=int(score(q,pred)['strict'])
            stats[mode]=[int((indices==y).sum()),passed]
        report[n]=stats
    return report


if __name__=='__main__':
    out=audit()
    print(out)
    (rr.ROOT/'test_runtime_rank.json').write_text(json.dumps(out))
