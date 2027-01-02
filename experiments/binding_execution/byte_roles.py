"""PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 python -m experiments.binding_execution.byte_roles
Supervised byte roles, learned transition support, previous ranker and executor.
No delimiters or expression identifiers supplied to decoding.
"""
import json
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import groupby
from pathlib import Path

import numpy as np

from .byte_rank import execute, rename, train
from .run import Quad, build, score, signed_cell


def examples(seed, varied):
    r=random.Random(seed)
    layout=random.Random(seed+3000)
    def gap(default):
        if varied==3:
            return layout.choice([b'',b' ',b'  ',b'\t',b'\t\t'])
        return b' '*(layout.randrange(1+varied) if varied else default)
    for i in range(512):
        names=[bytes(r.choices(b'abcdefghijklmnop',k=r.randint(1,3))) for _ in range(4)]
        x,y=names[:2]
        parts=[]
        for key in names:
            parts.extend([('key',key),('left',gap(1)),('assign',b'='),
                          ('right',gap(1)),('number',str(r.randint(10,99)).encode()),('end',b'\n')])
        parts.extend([('x',x),('afterx',gap(0))])
        if i%2:
            parts.extend([('mul',b'*'),('beforecopy',gap(0)),('copy',x),
                          ('aftercopy',gap(0)),('add',b'+')])
        else:
            parts.append(('sub',b'-'))
        parts.extend([('beforey',gap(0)),('y',y),('suffix',b' => ')])
        yield [(tag,b) for tag,span in parts for b in span]


def learn(seed,varied,nearest=True,local=False):
    emissions=defaultdict(set)
    links=defaultdict(set)
    for row in examples(seed,varied):
        last='start'
        for tag,b in row:
            emissions[b].add(tag)
            links[last].add(tag)
            last=tag
        links[last].add('stop')
    # Unseen bytes inherit the closest observed byte's possible labels.
    choices=[tuple(sorted(emissions[min(emissions,key=lambda v:abs(v-b))]))
             if nearest or b in emissions else () for b in range(256)]

    @lru_cache(maxsize=1024)
    def decode(pattern):
        if local:
            return tuple(c[0] for c in pattern) if all(pattern) else ()
        paths={'start':None}
        for allowed in pattern:
            nxt={}
            for tag in allowed:
                for prev,path in paths.items():
                    if tag in links[prev]:
                        nxt[tag]=(tag,path)
                        break
            if not nxt:
                return ()
            paths=nxt
        node=next((v for k,v in paths.items() if 'stop' in links[k]),None)
        result=[]
        while node:
            tag,node=node
            result.append(tag)
        return tuple(reversed(result))
    return lambda p: decode(tuple(choices[b] for b in p))


def infer(p,decoder,model,table):
    tags=decoder(p)
    if not tags:
        return b''
    fields=defaultdict(list)
    for t,chunk in groupby(zip(tags,p),key=lambda z:z[0]):
        fields[t].append(bytes(b for _,b in chunk))
    keys=fields['key']
    if (not keys or len(keys)!=len(fields['number']) or
            len(fields['x'])!=1 or len(fields['y'])!=1):
        return b''
    square=bool(fields['mul'])
    if square==bool(fields['sub']) or (square and fields['copy']!=fields['x']):
        return b''
    try:
        vals=list(map(int,fields['number']))
    except ValueError:
        return b''
    if any(not 0<=v<=99 for v in vals):
        return b''
    spans=keys+fields['x']+fields['y']
    width=max(map(len,spans))
    x=np.frombuffer(b''.join(k.ljust(width,b'\0') for k in spans),np.uint8).reshape(-1,width)
    cost,age=model
    if x.max()>=len(cost):
        return b''
    scores=cost[x[-2:,None,:],x[None,:-2,:]].sum(-1)+age*np.arange(len(keys))/len(keys)
    # Under the endpoint margin, all mismatches score below zero.
    if np.any(scores.max(1)<0):
        return b""
    return execute(vals,scores.argmax(1),square,table)


def layout(q,panel):
    if panel not in ('compact','wide','tabs','longgap'):
        return rename(q,panel)
    def change(p):
        if panel=='compact':
            return p.replace(b' = ',b'=')
        gap={'wide':b'  ','tabs':b'\t'*4,'longgap':b' '*11}[panel]
        p=p.replace(b' = ',gap+b'='+gap)
        for op in (b'*',b'+',b'-'):
            p=p.replace(op,gap+op+gap)
        return p
    return Quad(tuple(map(change,q.prompts)),q.answers)


def worker(seed):
    model=train(seed)[0][0]
    table=signed_cell()
    decoders=[learn(seed,False),learn(seed,True,False),learn(seed,True),learn(seed,True,local=True),learn(seed,2),learn(seed,3)]
    out={}
    for i,f in enumerate(('sub','square_add')):
        for j,panel in enumerate(('short','renamed','overwritten','prefix','unseen','compact','wide','longgap','tabs')):
            rows=build(2300000+seed*20+i*9+j,f,panel if j<3 else 'overwritten',32)
            counts=np.zeros((len(decoders),3),int)
            for row in rows:
                q=layout(row,panel)
                for m,decoder in enumerate(decoders):
                    preds=[infer(p,decoder,model,table) for p in q.prompts]
                    s=score(q,preds)
                    counts[m]+=[s['strict'],s['exact'],s['terminated']]
            out[f+'/'+panel]=counts.tolist()
    return {'seed': seed,'counts': out}


if __name__=='__main__':
    with ProcessPoolExecutor(8) as pool:
        runs=list(pool.map(worker,range(3201,3217)))
    totals={k:np.sum([r['counts'][k] for r in runs],0).tolist() for k in runs[0]['counts']}
    report={'models': ['fixed','varied_exact','varied_nearest','local_first','repeat_space','repeat_tab'],
                'metrics': ['strict','exact','terminated'],'totals': totals,'runs': runs}
    print({k:[a[0] for a in v] for k,v in totals.items()})
    Path(__file__).with_suffix('.json').write_text(json.dumps(report))
