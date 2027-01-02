"""OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src python -m experiments.binding_execution.graph_transfer
Extract straight-line AST fragments. Learn only the edges; operations, inputs
and output routing are supplied. Distractor assignments are synthetic.
"""
import ast
import calendar
import colorsys
import hashlib
import inspect
import json
import multiprocessing as mp
import operator
import random
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import runtime_rank as rr
from .neural_state import LINE, ROOT, batch, compile_scores, measure

START=[np.asarray(t) for t in json.loads((ROOT/'runtime_weights.json').read_text())['margin']]
FUNCS=[calendar.timegm,colorsys.rgb_to_yiq,colorsys.hsv_to_rgb]
OPS={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Mod:operator.mod}


def fragment(f):
    body=ast.parse(inspect.getsource(f)).body[0].body
    return [(n.targets[0].id,n.value) for n in body if isinstance(n,ast.Assign)
            and isinstance(n.targets[0],ast.Name) and isinstance(n.value,ast.BinOp)
            and n.targets[0].id!='days']


def cases(f,r):
    if f is calendar.timegm:
        day=r.randint(1,26)
        minute=r.randrange(58)
        def make(d,m):
            return {'days': d-1,'hour': 7,'minute': m,'second': 5},calendar.timegm((1970,1,d,7,m,5))
        return [make(d,m) for d,m in [(day,minute),(day+1,minute),(day,minute+1)]]
    a,b,c=r.uniform(.1,.6),r.uniform(.1,.6),r.uniform(.1,.6)
    def make(x,y):
        env={'r': x,'g': y,'b': c} if f is colorsys.rgb_to_yiq else {'h': x,'s': y,'v': c,'i': int(x*6)}
        return env,f(x,y,c)
    return [make(a,b),make(a+.25,b),make(a,b+.25)]


def compile_graph(f,gap,r):
    rows=cases(f,r)
    keys=list(rows[0][0])
    r.shuffle(keys)
    # Storage cells are vectors of baseline, two interventions and nuisance.
    values=[(i+9,)*4 for i in range(len(keys))]
    history=keys.copy()
    for k in keys:
        history.append(k)
        values.append(tuple(env[k] for env,_ in rows)+(rows[0][0][k],))
    xs=[]
    labels=[]
    def read(k):
        d=len(history)
        x=np.zeros((d,17))
        x[:,:8]=[rr.compare(k,s) for s in history]
        x[:,9:]=x[:,:8]>0
        x[:,8]=np.log1p(np.arange(d)[::-1])/3*min(1,np.log(65)/np.log(d))
        xs.append(x)
        labels.append(d-1-history[::-1].index(k))
        return ('read',len(xs)-1)
    def parse(n):
        if isinstance(n,ast.Name): return read(n.id)
        if isinstance(n,ast.Constant): return ('const',n.value)
        assert isinstance(n,ast.BinOp) and type(n.op) in OPS
        return OPS[type(n.op)],parse(n.left),parse(n.right)
    program=[]
    for dest,node in fragment(f):
        for j in range(gap):
            key=r.choice(keys)
            new=key[:-1]+chr(ord(key[-1])^r.choice((1,2,4,8)))
            if not new.isidentifier() or new in keys or new in history: new='noise_'+str(j)
            history.append(new)
            program.append(('input',(11,11,11,29)))
        program.append(parse(node))
        history.append(dest)
        keys.append(dest)
    outputs=[read(k) for k in (['seconds'] if f is calendar.timegm else
                              ['y','i','q'] if f is colorsys.rgb_to_yiq else ['v','p','q','t','i'])]
    expected=[z for _,z in rows]+[rows[0][1]]
    def run(edges):
        cells=values.copy()
        def evaluate(node):
            op,a,*rest=node
            if op=='read': return cells[edges[a]]
            if op=='input': return a
            if op=='const': return (a,)*4
            return tuple(op(x,y) for x,y in zip(evaluate(a),evaluate(rest[0])))
        for node in program: cells.append(evaluate(node))
        result=[]
        for vals in zip(*(evaluate(o) for o in outputs)):
            if f is calendar.timegm: result.append(vals[0])
            elif f is colorsys.rgb_to_yiq: result.append(vals)
            else:
                v,p,q,t,i=vals
                result.append(((v,t,p),(q,v,p),(p,v,t),(p,q,v),(t,p,v),(v,p,q))[int(i)%6])
        return result==expected,result[0]==expected[0],result[0]==result[3]
    assert run(labels)[0]
    return np.vstack(xs),np.cumsum([len(x) for x in xs]),np.array(labels),run


def train(seed,mode):
    p=[a.copy() for a in START]
    rng=np.random.default_rng(seed)
    control=np.random.default_rng(seed+161000)
    m=[0]*3
    v=[0]*3
    # Train from relative ordering only. Exact older key vs a recent mismatch,
    # and distinct ages for two equal keys. No target program examples.
    for step in range(320):
        x=np.zeros((128,2,17))
        age=rng.uniform(0,np.log(65)/3,(128,2))
        x[:,:,8]=np.sort(age,axis=1)
        x[:96,:,8]=x[:96,::-1,8].copy()
        bit=rng.integers(8,size=96)
        x[np.arange(96),1,bit]=1
        x[np.arange(96),1,9+bit]=1
        x=x.reshape(-1,17)
        h,s=rr.forward(x,p)
        diff=s[::2]-s[1::2]
        signs=control.choice([-1,1],size=128) if mode=="shuffled" else 1
        g=-signs/(1+np.exp(signs*diff))/128
        gradients=rr.grad(x,h,np.column_stack([g,-g]).ravel(),p[2])
        if mode=='protected':
            # Penalize drift under the original source readout.
            z=rr.TEACH[control.integers(len(rr.TEACH),size=256)]
            old=[*p[:2],*rr.BASE[2:]]
            hh,ll=rr.forward(z,old)
            reg=rr.grad(z,hh,(ll-rr.forward(z,rr.BASE)[1])/len(z),old[2])
            for i in range(2): gradients[i]+=reg[i]
        for i,d in enumerate(gradients[:3]):
            if mode=='head' and i<2: continue
            m[i]=.9*m[i]+.1*d
            v[i]=.999*v[i]+.001*d*d
            p[i]-=(.004 if i==2 else .0005)*m[i]/(np.sqrt(v[i])+1e-8)
    return p


def evaluate(p):
    stats={}
    for key,graphs in GRAPHS.items():
        counts=np.zeros(6,int)
        for x,ends,gold,run in graphs:
            logits=rr.forward(x,p)[1]
            edges=[int(np.argmax(logits[a:b])) for a,b in zip([0,*ends[:-1]],ends)]
            ok,base,invariant=run(edges)
            counts+=[len(gold),sum(gold==edges),int(np.array_equal(edges,gold)),ok,base,invariant]
        stats[key]=counts.tolist()
    stats['runtime']=[int((rr.pointer(x,p)==y).sum()) for x,y in rr.TEST.values()]
    old=[*p[:2],*rr.BASE[2:]]
    stats['source']=measure(rr.OLD,batch(rr.OLD,rr.PROBE,compile_scores(old,1),LINE,'long'))
    return stats


def worker(job):
    seed,mode=job
    p=train(seed,mode)
    return {'seed': seed,'mode': mode,'stats': evaluate(p),
                'weights': [a.tolist() for a in p] if seed==8411 else None}


def setup():
    global GRAPHS
    rr.data()
    r=random.Random(97151)
    GRAPHS={f.__name__+'/'+str(gap):[compile_graph(f,gap,r) for _ in range(16)]
            for f in FUNCS for gap in (0,16,64,256)}


if __name__=='__main__':
    setup()
    base=evaluate(START)
    modes=['head','shared','protected','shuffled']
    with ProcessPoolExecutor(8,mp_context=mp.get_context('fork')) as pool:
        runs=list(pool.map(worker,[(s,m) for s in range(8411,8419) for m in modes]))
    for mode in ['base']+modes:
        group=[base] if mode=='base' else [r['stats'] for r in runs if r['mode']==mode]
        print(mode,np.sum([s[k] for s in group for k in GRAPHS],axis=0),
              [sum(s['runtime']) for s in group],[s['source'][2] for s in group])
    weights={r['mode']:r.pop('weights') for r in runs if r['seed']==8411}
    (ROOT/'graph_weights.json').write_text(json.dumps(weights))
    (ROOT/'graph_transfer.json').write_text(json.dumps({
        'hashes': {f.__name__:hashlib.sha256(inspect.getsource(f).encode()).hexdigest() for f in FUNCS},
        'fields': ['edges','correct_edges','exact_graph','strict_four','baseline_output','nuisance_stable'],
        'runtime_order': list(rr.TEST),'base': base,'runs': runs}))
