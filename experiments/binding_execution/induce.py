"""PYTHONPATH=.:src python -m experiments.binding_execution.induce
Train two opaque unary routines from labelled binary functions, then freeze.
Prior: small integer projections and a periodic difference on either side
of an optional learned breakpoint. No unary value or projection labels.
"""
import json
import random
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from .grow import OPS, TASKS, chain, fit

TRAIN=list(product(range(-6,7),repeat=2))
PROBES=list(product(range(-4,5),repeat=2))
TEST=[p for p in product(range(-16,17),repeat=2) if p not in TRAIN]
TARGETS={'larger':max,'smaller':min,'distance_product':lambda x,y:abs(x*y-1),
         'mid_gap':lambda x,y:abs(x-y)//2,'shifted':lambda x,y:(x*y+y)//2,
         'control':lambda x,y:x*y+x-y,'outside':lambda x,y:(x+y)//3}


def periodic(seq):
    for k in range(1,7):
        if len(seq)>=3*k and all(v==seq[i%k] for i,v in enumerate(seq)):
            return tuple(seq[:k])


def induce(rows,split=True,period=True):
    candidates=[]
    for a,b in product(range(-2,3),repeat=2):
        if a<0 or (a==0 and b<=0):
            continue
        values={}
        for x,y,v in rows:
            z=a*x+b*y
            if values.setdefault(z,v)!=v:
                break
        else:
            lo,hi=min(values),max(values)
            if hi-lo+1!=len(values):
                continue
            d=[values[z+1]-values[z] for z in range(lo,hi)]
            for cut in ([lo]+list(range(lo+3,hi-2)) if split else [lo]):
                left=periodic(d[:cut-lo]) if cut>lo else periodic(d)
                right=periodic(d[cut-lo:])
                if not left or not right or (not period and max(len(left),len(right))>1):
                    continue
                cost=len(right)+(len(left)+1 if cut>lo else 0)
                candidates.append((cost,a,b,lo,cut,values[cut],left,right))
    return min(candidates) if candidates else None


def routine(spec):
    _,_a,_b,lo,cut,base,left,right=spec
    def call(z):
        n=z-cut
        seq=right if n>=0 else left
        # The left pattern was observed starting at lo.
        start=(cut-lo)%len(seq) if n<0 else 0
        q,r=divmod(n,len(seq))
        return base+q*sum(seq)+sum((seq+seq)[start:start+r])
    return call


def search(ops):
    # Same binary grammar as grow.py. Every learned routine is allowed
    # both inside a tree and at the output, independent of its training task.
    layers=[]
    seen=set()
    for size in range(6):
        level=[]
        def save(sig,t, level=level):
            if sig not in seen:
                seen.add(sig)
                level.append((sig,t))
        if not size:
            for j,k in enumerate(('x','y','1')):
                save(tuple((x,y,1)[j] for x,y in PROBES),k)
        else:
            for name,fn in ops.items():
                for s,t in layers[-1]:
                    save(tuple(map(fn,s)),(name,t))
        for i in range(size if size<5 else 0):
            for s,t in layers[i]:
                for u,v in layers[size-1-i]:
                    for name,fn in OPS.items():
                        if name!='-' and s>u:
                            continue
                        save(tuple(map(fn,s,u)),(name,t,v))
        layers.append(level)
    return layers


def execute(t,x,y,ops):
    if isinstance(t,str):
        return {'x':x,'y':y,'1':1}[t]
    a=execute(t[1],x,y,ops)
    if len(t)==2:
        return ops[t[0]](a)
    return OPS[t[0]](a,execute(t[2],x,y,ops))


def worker(mode):
    specs={}
    ops={}
    sources=[TASKS['distance'],TASKS['half']]
    if mode=='expanded':
        sources.append(TARGETS['outside'])
    for i,source in enumerate(sources):
        rows=[(x,y,source(x,y)) for x,y in TRAIN]
        spec=induce(rows,split=mode!='no_split',period=mode!='no_period')
        if spec and mode!='base':
            name='u'+str(i)
            specs[name]=spec
            f=routine(spec)
            assert all(f(spec[1]*x+spec[2]*y)==v for x,y,v in rows)
            ops[name]=f
    layers=search(ops)
    results={}
    targets=dict(TARGETS)
    if mode=='expanded':
        targets['third_product']=lambda x,y:(x*y-1)//3
    for key,target in targets.items():
        runs=[]
        for seed in range(16):
            rng=random.Random(seed+7300)
            order=rng.sample(range(len(PROBES)),len(PROBES))
            idx,trace=fit(layers,target,order,True,8,grid=PROBES)
            tree=trace[-1][1]
            correct=chains=0
            if tree is not None:
                def predict(x,y, tree=tree):
                    return execute(tree,x,y,ops)
                correct=sum(predict(*p)==target(*p) for p in TEST)
                for _ in range(64):
                    a,b,c=[rng.randint(7,25) for _ in range(3)]
                    p=f'a=1\nb={b}\nc={c}\na={a}\na+b+c+a => '.encode()
                    chains+=chain(p,predict)==target(target(target(a,b),c),a)
            runs.append([tree,correct,chains,len(idx)])
        results[key]={'perfect': sum(r[1]==len(TEST) for r in runs),
                          'chains': sum(r[2] for r in runs),'empty': sum(r[0] is None for r in runs),
                          'sample': runs[0],'hits': [r[1] for r in runs]}
    return {'specs': specs,'layers': list(map(len,layers)),'results': results}


if __name__=='__main__':
    modes=['base','no_split','no_period','both','expanded']
    with ProcessPoolExecutor(5) as pool:
        out=dict(zip(modes,pool.map(worker,modes)))
    for k,v in out.items():
        print(k,v['specs'],[(n,a['perfect'],a['chains']) for n,a in v['results'].items()])
    Path(__file__).with_suffix('.json').write_text(json.dumps(out))
