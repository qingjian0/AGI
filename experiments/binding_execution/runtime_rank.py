"""OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src python -m experiments.binding_execution.runtime_rank
CPython 3.12. Train a 16-way pointer on real opcode histories, test held modules.
"""
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from .neural_state import LINE, ROOT, batch, compile_scores, measure, source_cases
from .runtime_data import collect

BASE=[np.asarray(x) for x in json.loads((ROOT/'neural_weights.json').read_text())['params']]


@lru_cache(None)
def compare(a,b):
    x,y=a.encode(),b.encode()
    n=max(len(x),len(y))
    diff=np.frombuffer(x.ljust(n,b'\0'),np.uint8)^np.frombuffer(y.ljust(n,b'\0'),np.uint8)
    return np.unpackbits(diff.reshape(-1,1),axis=1).sum(0).clip(0,2)


def encode(rows):
    n=len(rows[0][1])
    x=np.zeros((len(rows),n,17))
    x[:,:,8]=np.log1p(np.arange(n))/3
    for j,(q,window,line,label) in enumerate(rows):
        x[j,:,:8]=[compare(q,k) for k,_ in window]
        x[j,:,9:]=x[j,:,:8]>0
        assert label==next(i for i,(k,_) in enumerate(window) if k==q)
    return x,np.array([row[-1] for row in rows])


def data():
    global TRAIN,TEST,OLD,TEACH,PROBE,INFO
    small,files=collect()
    large,_=collect(64)
    TRAIN=encode([row for (s,k),rows in small.items() if not s for row in rows])
    TEST={}
    for size,groups in [(16,small),(64,large)]:
        for (s,k),rows in groups.items():
            if not s:
                continue
            if len(rows)>3200:
                ids=np.random.default_rng(655).choice(len(rows),3200,replace=False)
                rows=[rows[i] for i in ids]
            TEST[str(size)+'/'+k]=encode(rows)
    # No held source labels in distillation or pointer optimization.
    _,source,_=source_cases()
    OLD=source
    PROBE=np.linspace(0,440,72,dtype=int)
    from .neural_state import encode as local_encode
    TEACH=np.vstack([local_encode(np.arange(6561),i) for i in range(2)])
    INFO={'files': files,'train': {k:len(v) for (s,k),v in small.items() if not s},
              'test': {k:len(y) for k,(x,y) in TEST.items()}}


def forward(x,params):
    w,b,v,c=params
    h=np.tanh(x@w+b)
    return h,h@v+c


def grad(x,h,g,v):
    dh=g[:,None]*v*(1-h*h)
    return [x.T@dh,dh.sum(0),h.T@g,np.array([g.sum()])]


def train(seed,mode):
    rng=np.random.default_rng(seed)
    p=[a.copy() for a in BASE]
    ref=forward(TEACH,BASE)[1]
    if mode=='linear':
        p=[np.zeros(2)]
    if mode in ('adapter','margin'):
        # A task-specific readout on frozen nonlinear features.
        p[2]=np.zeros_like(p[2])
    if mode=='margin':
        # Generic counterexamples, independent of test traces. Compare a
        # distant exact key with each recent one-bit mismatch and enforce
        # monotone recency among otherwise identical writes.
        probe=np.zeros((73,17))
        probe[:65,8]=np.log1p(np.arange(65))/3
        probe[65:,:8]=np.eye(8)
        probe[65:,9:]=np.eye(8)
        phi=forward(probe,p)[0]
        delta=np.vstack([phi[64]-phi[65:],(phi[:64]-phi[1:65])*32])
    m=[0]*4
    u=[0]*4
    for step in range(450):
        idx=rng.integers(len(TRAIN[1]),size=48)
        x=TRAIN[0][idx].reshape(-1,17)
        if mode=='linear':
            design=np.column_stack((x[:,:8].sum(1),x[:,8]))
            l=design@p[0]
        else:
            h,l=forward(x,p)
        l=l.reshape(48,16)
        g=np.exp(l-l.max(1,keepdims=True))
        g/=g.sum(1,keepdims=True)
        g[np.arange(48),TRAIN[1][idx]]-=1
        grads=[design.T@g.ravel()/48] if mode=='linear' else grad(x,h,g.ravel()/48,p[2])
        if mode=='margin':
            grads[2]-=.4*delta.T@(1/(1+np.exp(delta@p[2])))/len(delta)
        sample=rng.integers(len(ref),size=192)
        if mode=='replay':
            z=TEACH[sample]
            hh,ll=forward(z,p)
            reg=grad(z,hh,(ll-ref[sample])*.12/len(z),p[2])
            grads=[a+b for a,b in zip(grads,reg)]
        for i,d in enumerate(grads):
            if i==3 or (mode in ('adapter','margin') and i!=2):
                continue
            m[i]=.9*m[i]+.1*d
            u[i]=.999*u[i]+.001*d*d
            p[i]-=(.04 if mode in ('adapter','linear','margin') else .005)*m[i]/(np.sqrt(u[i])+1e-8)
    return p


def pointer(x,p):
    if p is None:
        return np.zeros(len(x),int)
    if len(p)==1:
        scores=x[:,:,:8].sum(2)*p[0][0]+x[:,:,8]*p[0][1]
    else:
        scores=forward(x,p)[1]
    # Reverse tie-breaking avoids inadvertently solving chronology in a tie.
    return scores.shape[1]-1-scores[:,::-1].argmax(1)


def evaluate(p,mode):
    result={}
    for k,(x,y) in TEST.items():
        pred=(x[:,:,:8].sum(2)==0).argmax(1) if mode=='explicit' else pointer(x,p)
        ok=pred==y
        repeated=(x[:,:,:8].sum(2)==0).sum(1)>1
        result[k]=[int(ok.sum()),len(y),int(ok[repeated].sum()),int(repeated.sum())]
    old=BASE if mode in ('adapter','recent','linear','explicit','margin') else p
    probs=compile_scores(old,1)
    result['source']=measure(OLD,batch(OLD,PROBE,probs,LINE,'long'))
    return result


def worker(job):
    seed,mode=job
    p=train(seed,mode)
    return {'seed': seed,'mode': mode,'scores': evaluate(p,mode),
                'weights': [a.tolist() for a in p] if seed==4501 else None}


if __name__=='__main__':
    import multiprocessing as mp
    data()
    modes=['tune','replay','adapter','linear','margin']
    with ProcessPoolExecutor(8,mp_context=mp.get_context('fork')) as pool:
        runs=list(pool.map(worker,[(s,m) for s in range(4501,4509) for m in modes]))
    baselines={'explicit':evaluate(None,'explicit'),'recent':evaluate(None,'recent'),'base':evaluate(BASE,'base')}
    weights={r['mode']:r.pop('weights') for r in runs if r['seed']==4501}
    print(INFO['train'],INFO['test'])
    for mode in [*baselines,*modes]:
        scores=[baselines[mode]] if mode in baselines else [r['scores'] for r in runs if r['mode']==mode]
        print(mode,[np.sum([v for row in scores for k,v in row.items() if k.startswith(n)],axis=0).tolist() for n in ['16/','64/']],np.mean([r['source'] for r in scores],0))
    (ROOT/'runtime_weights.json').write_text(json.dumps(weights))
    Path(__file__).with_suffix('.json').write_text(json.dumps({'info': INFO,
        'pointer_fields': ['correct','count','repeated_correct','repeated_count'],
        'source_fields': ['cases','exact','hits','positive','detected'],'baselines': baselines,'runs': runs}))
