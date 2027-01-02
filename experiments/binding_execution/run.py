"""PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python experiments/binding_execution/run.py
Structured diagnostic. Formatting, traversal, sign and multiplication loop are given.
"""
import json
import keyword
import random
import re
import string
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from agi_ai.causal_quad import Quad, score


# Preserve causal_dependency.run.build without requiring its Torch checkpoints.
def build(seed, family, panel, count=16):
    rng=random.Random(seed)
    rows=[]
    used=set()
    for _ in range(30000):
        names=(rng.sample(list(string.ascii_lowercase),4) if panel=="short"
               else ["".join(rng.sample(string.ascii_lowercase,3)) for _ in range(4)])
        if len(set(names))!=4 or any(keyword.iskeyword(name) for name in names):
            continue
        x,y,_u,_v=names
        values=rng.sample(range(11,100),4)
        order=rng.sample(range(4),4)
        stale=rng.sample(range(11,100),4) if panel=="overwritten" else []
        stale_code="".join(f"{names[i]} = {stale[i]}\n" for i in order) if stale else ""
        expression=f"{x}-{y}" if family=="sub" else f"{x}*{x}+{y}"
        prompts,answers=[],[]
        for c,n in ((False,False),(True,False),(False,True),(True,True)):
            vals=values.copy()
            if c:
                vals[0],vals[1]=vals[1],vals[0]
            if n:
                vals[2],vals[3]=vals[3],vals[2]
            assignments=stale_code+"".join(f"{names[i]} = {vals[i]}\n" for i in order)
            ns={}
            # Source exclusively constructed from random identifiers and integer literals.
            exec(compile(assignments,"<generated assignments>","exec"),{"__builtins__":{}},ns)  # noqa: S102
            result=eval(compile(expression,"<generated expression>","eval"),{"__builtins__":{}},ns)
            prompts.append((assignments+expression+" => ").encode())
            answers.append((str(result)+"\n").encode())
        if answers[0]==answers[1] or any(p in used for p in prompts):
            continue
        if not all((set(a)&set(b"0123456789"))-set(p) for p,a in zip(prompts,answers,strict=True)):
            continue
        q=Quad(tuple(prompts),tuple(answers))
        rows.append(q)
        used.update(prompts)
        if len(rows)==count:
            return rows
    raise RuntimeError(f"insufficient noncopy quadruples: {family}, {panel}, {len(rows)}")


def fit(seed,held=False):
    rng=np.random.default_rng(seed)
    # Pairwise latest-write ranking, single-letter names only.
    pairs=[]
    for _ in range(512):
        keys=rng.integers(0,4,8).tolist()
        q=int(rng.choice(keys))
        x=features(keys,q)
        pairs.extend(x[max(i for i,k in enumerate(keys) if k==q)]-x)
    diff=np.array(pairs)
    w=np.zeros(2)
    for _ in range(300):
        w+=2*(diff.T@(1/(1+np.exp(diff@w))))/len(diff)
    # Shared decimal transition network, no complete programs in training.
    a,b,c,op=np.indices((10,10,2,2)).reshape(4,-1)
    x=np.column_stack([np.eye(10)[a],np.eye(10)[b],c,op])
    t=a+(1-2*op)*(b+c)
    y=np.eye(20)[t%10+10*((t<0)|(t>=10))]
    keep=(3*a+7*b+c+2*op)%10!=0 if held else np.ones(len(a),bool)
    params=[rng.normal(0,.25,(22,96)),np.zeros(96),rng.normal(0,.15,(96,20)),np.zeros(20)]
    m=[0]*4
    v=[0]*4
    for step in range(1,401):
        u,d,z,e=params
        h=np.tanh(x@u+d)
        l=h@z+e
        p=np.exp(l-l.max(1,keepdims=True))
        g=(p/p.sum(1,keepdims=True)-y)/len(y)
        g[~keep]=0
        r=(g@z.T)*(1-h*h)
        for i,grad in enumerate([x.T@r,r.sum(0),h.T@g,g.sum(0)]):
            m[i]=.9*m[i]+.1*grad
            v[i]=.999*v[i]+.001*grad**2
            params[i]-=.015*m[i]/(np.sqrt(v[i])+1e-8)
    logits=np.tanh(x@u+d)@z+e
    table=logits.argmax(1).reshape(10,10,2,2).tolist()
    return w,table,int((logits.argmax(1)==y.argmax(1)).sum())


def features(keys,q):
    return np.array([[float(k==q),i/len(keys)] for i,k in enumerate(keys)])


def decimal(a,b,sub,table):
    out=[]
    carry=0
    while a or b or carry:
        code=table[a%10][b%10][carry][sub]
        carry,digit=divmod(code,10)
        out.append(str(digit))
        a,b=a//10,b//10
        if len(out)>16:
            raise ArithmeticError
    return int(''.join(out[::-1]) or '0')


def predict(prompt,w,table):
    *lines,expr=prompt.splitlines()
    keys,vals=zip(*(line.split(b' = ') for line in lines))
    x,y=re.findall(rb'[a-z]+',expr)[::2] if b'*' in expr else expr.split(b' ')[0].split(b'-')
    def read(q):
        if w is None:
            return int(dict(zip(keys,vals))[q])
        return int(vals[(features(keys,q)@w).argmax()])
    a,b=read(x),read(y)
    if w is None:
        result=a*a+b if b'*' in expr else a-b
    elif b'*' in expr:
        result=b
        for _ in range(a):
            result=decimal(result,a,0,table)
    else:
        result=(-1 if a<b else 1)*decimal(max(a,b),min(a,b),1,table)
    return f'{result}\n'.encode()


def signed_cell():
    # Fixed ordinal features and interaction terms. Fit signed change before
    # the explicit base-10 decoder, using exactly the same 360 rows.
    a,b,c,op=np.indices((10,10,2,2)).reshape(4,-1)
    keep=(3*a+7*b+c+2*op)%10!=0
    x=np.column_stack([a,b,c,op*b,op*c])
    y=a+(1-2*op)*(b+c)
    weights=np.linalg.lstsq(x[keep],y[keep],rcond=None)[0]
    t=np.rint(x@weights).astype(int)
    assert (t==y).all() and keep.sum()==360
    return (t%10+10*((t<0)|(t>=10))).reshape(10,10,2,2).tolist()


def worker(seed):
    w,table,hits=fit(seed)
    _,partial,partial_hits=fit(seed,True)
    signed=signed_cell()
    out={}
    for i,f in enumerate(('sub','square_add')):
        for j,panel in enumerate(('short','renamed','overwritten')):
            data=build(900000+seed*10+3*i+j,f,panel,64)
            for name,weights in [('full',w),('signed_held',w),('held_cells',w),('no_order',w*[1,0]),('recent',w*[0,1]),('explicit',None)]:
                counts=np.zeros(4,dtype=int)
                for q in data:
                    try:
                        pred=[predict(p,weights,partial if name=="held_cells" else signed if name=="signed_held" else table) for p in q.prompts]
                    except ArithmeticError:
                        pred=[b'']*4
                    s=score(q,pred)
                    counts+=[s['strict'],s['exact'],s['causal_output_changed'],s['nuisance_output_unchanged']]
                out[f+'/'+panel+'/'+name]=counts.tolist()
    return {"seed": seed,"rank": w.tolist(),"cells": hits,"partial_cells": partial_hits,"counts": out}


if __name__=='__main__':
    with ProcessPoolExecutor(8) as pool:
        runs=list(pool.map(worker,range(1601,1617)))
    totals={k:np.sum([r['counts'][k] for r in runs],0).tolist() for k in runs[0]['counts']}
    print([r['cells'] for r in runs],sum(r['partial_cells'] for r in runs),{k:v for k,v in totals.items() if 'held' in k})
    assert all(v[:2]==[1024,4096] for k,v in totals.items() if k.endswith('/explicit'))
    Path(__file__).with_name('results.json').write_text(json.dumps({
        "fields": ['strict','exact','causal_changed','nuisance_unchanged'],"totals": totals,"runs": runs},indent=None))
