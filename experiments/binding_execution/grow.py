"""PYTHONPATH=.:src python -m experiments.binding_execution.grow
Bottom-up expression growth with observational merging and active examples.
Only final scalar outputs of binary calls are supplied. The grid is public.
"""
import json
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from .answer_only import lex

GRID=list(product(range(-2,3),repeat=2))
OPS={'+':lambda a,b:a+b,'-':lambda a,b:a-b,'*':lambda a,b:a*b}
TASKS={
    'product_shift':lambda x,y:(x+1)*(y-1),
    'cross':lambda x,y:x*y+x-y,
    'cubic':lambda x,y:(x-y)*(x*y+1),
    'quartic':lambda x,y:(x*x-y)*(y*y),
    'distance':lambda x,y:abs(x-y),
    'max':max,
    'half':lambda x,y:(x+y)//2,
}


def grow(absolute=0,budget=4,grid=GRID):
    layers=[]
    seen={}
    for size in range(budget+1):
        layer=[]
        def add(values,tree, layer=layer):
            if values not in seen:
                seen[values]=tree
                layer.append((values,tree))
        if size==0:
            for j,name in enumerate(('x','y','1')):
                add(tuple((x,y,1)[j] for x,y in grid),name)
        if size and absolute:
            for a,t in layers[-1]:
                add(tuple(map(abs,a)),('abs',t))
        for i in range(size):
            for a,t in layers[i]:
                for b,u in layers[size-i-1]:
                    for op,fn in OPS.items():
                        if op!='-' and a>b:
                            continue
                        add(tuple(map(fn,a,b)),(op,t,u))
        layers.append(layer)
    if absolute==2:
        layers.append([])
        for old in layers[:-1]:
            for a,t in old:
                values=tuple(v//2 for v in a)
                if values not in seen:
                    seen[values]=('half',t)
                    layers[-1].append((values,seen[values]))
    return layers


def apply(t,x,y):
    if isinstance(t,str):
        return {'x':x,'y':y,'1':1}[t]
    a=apply(t[1],x,y)
    if t[0]=='half':
        return a//2
    if t[0]=='abs':
        return abs(a)
    return OPS[t[0]](a,apply(t[2],x,y))


def chain(prompt,fn):
    # Inherited tokenizer. A single opaque glyph, left fold and latest-write
    # binding are given for the transfer test, not inferred from training.
    tokens=lex(prompt)
    env={}
    i=0
    while i+1<len(tokens) and tokens[i+1].isdigit():
        env[tokens[i]]=int(tokens[i+1])
        i+=2
    value=env[tokens[i]]
    for j in range(i+1,len(tokens),2):
        assert tokens[j]==b'+'
        value=fn(value,env[tokens[j+1]])
    return value


def fit(layers,answer,order,active,steps,grid=GRID):
    indices=order[:3]
    alive=[item for layer in layers for item in layer]
    trace=[]
    for step in range(steps):
        if step:
            unused=[i for i in order if i not in indices]
            if active:
                def impurity(i, alive=alive):
                    return -sum(v*v for v in Counter(sig[i] for sig,_ in alive).values())
                i=max(unused,key=impurity)
            else:
                i=unused[0]
            indices.append(i)
        for i in (indices if not step else [indices[-1]]):
            target=answer(*grid[i])
            alive=[item for item in alive if item[0][i]==target]
        trace.append([len(alive),alive[0][1] if alive else None])
        if not alive:
            break
    return indices,trace


def worker(extended):
    layers=grow(extended)
    results=[]
    for seed in range(32):
        r=random.Random(17300+seed)
        order=r.sample(range(len(GRID)),len(GRID))
        for name,fn in TASKS.items():
            held=[(x,y) for x,y in product(range(-5,10),repeat=2) if (x,y) not in GRID]
            cases=[]
            for _ in range(64):
                a,b,c=[r.randrange(10) for _ in range(3)]
                p=f'q=99\nqq={b}\nz={c}\nq={a}\nq+qq+z+q => '.encode()
                cases.append((p,fn(fn(fn(a,b),c),a)))
            for mode,limit,active in [('shallow',1,True),('initial',6,False),('random',6,False),('active',6,True)]:
                indices,trace=fit(layers[:limit+1],fn,order,active,1 if mode=='initial' else 6)
                t=trace[-1][1]
                exact=transfer=0
                if t is not None:
                    exact=sum(apply(t,x,y)==fn(x,y) for x,y in held)
                    transfer=sum(chain(p,lambda a,b, t=t:apply(t,a,b))==y for p,y in cases)
                results.append([seed,name,mode,indices,trace[0][0],trace[-1][0],t,exact,transfer])
    return [list(map(len,layers)),results]


def summarize(result):
    layers,rows=result
    summary={}
    for name,mode in product(TASKS,('shallow','initial','random','active')):
        subset=[r for r in rows if r[1:3]==[name,mode]]
        summary[name+'/'+mode]=[sum(r[7]==200 for r in subset),sum(r[8] for r in subset),
                                sum(r[6] is None for r in subset),sum(len(r[3]) for r in subset)]
    return {'layers': layers,'summary': summary,'rows': rows}


if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:
        reports=list(map(summarize,pool.map(worker,[0,1,2])))
    for report in reports:
        print(report['layers'],{k:v for k,v in report['summary'].items() if k.endswith('active')})
        report['examples']=report.pop('rows')[:28]
    Path(__file__).with_suffix('.json').write_text(json.dumps({
        'fields': ['seed','task','mode','grid_indices','initial_count','final_count','tree','held_hits','chain_hits'],
        'summary_fields': ['perfect_seeds','chain_hits','empty_seeds','labels_used'],
        'polynomial': reports[0],'with_abs': reports[1],'with_abs_and_half': reports[2]}))
