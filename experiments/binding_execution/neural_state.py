"""OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src python -m experiments.binding_execution.neural_state
One masked neural scorer, two memory topologies. Measured-only writes.
"""
import hashlib
import io
import json
import keyword
import sysconfig
import tokenize
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .local_state import BUDGET, NEAR, POW, P, draw, fit, mask

LINE=np.arange(441)[:,None]+np.array([-4,-3,-2,-1,1,2,3,4])
LINE=np.where((LINE>=0)&(LINE<441),LINE,441)
ROOT=Path(__file__).parent


def source_cases():
    """Real NAME tokens, including definitions. Targets hidden during inference."""
    root=Path(sysconfig.get_path('stdlib'))
    parts=[[],[]]
    hashes={}
    for split,files in enumerate([['argparse','dataclasses','inspect','pathlib','statistics','tarfile'],
                                  ['ast','decimal','enum','functools','logging/__init__','pprint','textwrap','zipfile/__init__']]):
        for name in files:
            path=root/(name+'.py')
            if not path.exists(): continue
            data=path.read_bytes()
            hashes[name]=hashlib.sha256(data).hexdigest()
            n=len(data.splitlines())//441
            rows=defaultdict(set)
            for t in tokenize.tokenize(io.BytesIO(data).readline):
                if t.type==tokenize.NAME and not keyword.iskeyword(t.string) and len(t.string)>=3:
                    block,i=divmod(t.start[0]-1,441)
                    if block<n: rows[block,t.string].add(i)
            for key,idx in sorted(rows.items()):
                if 3<=len(idx)<=30:
                    bits=np.zeros(441,bool)
                    bits[list(idx)]=True
                    parts[split].append(bits)
    return np.array(parts[0]),np.array(parts[1]),hashes


def encode(codes,linear):
    d=codes[:,None]//POW%3
    return np.column_stack([d==1,d==2,np.full(len(d),linear)]).astype(float)


def train(seed,source,joint):
    r=np.random.default_rng(seed)
    maps=[]
    for i in range(2048):
        y=mask(draw(r,'rect' if i%4==0 else 'tiny'),P)
        if i%2: y|=mask(draw(r,'tiny'),P)
        maps.append(y)
    maps=np.array(maps)
    params=[r.normal(0,.24,(17,32)),np.zeros(32),r.normal(0,.2,32),np.zeros(1)]
    m=[0]*4
    v=[0]*4
    for step in range(1200 if joint==2 else 600):
        linear=int(bool(joint) and step%2)
        data,near=(source,LINE) if linear else (maps,NEAR)
        ids=r.integers(len(data),size=256)
        # Oversample positives, then compensate in loss by inclusion probability.
        rows=data[ids]
        j=r.integers(441,size=256)
        j[:128]=(r.random((128,441))*rows[:128]).argmax(1)
        y=rows[np.arange(256),j]
        freq=rows.mean(1)
        weight=2/(1+y/freq)
        states=np.pad(rows.astype(int)+1,((0,0),(0,1)))[np.arange(256)[:,None],near[j]]
        states*=r.random(states.shape)<r.uniform(.1,.95,(256,1))
        x=encode(states@POW,linear)
        w,b,u,c=params
        h=np.tanh(x@w+b)
        g=(1/(1+np.exp(-(h@u+c)))-y)*weight/256
        dh=(g[:,None]*u)*(1-h*h)
        for k,grad in enumerate((x.T@dh,dh.sum(0),h.T@g,np.array([g.sum()]))):
            m[k]=.9*m[k]+.1*grad
            v[k]=.999*v[k]+.001*grad**2
            params[k]-=.006*m[k]/(np.sqrt(v[k])+1e-8)
    return params


def compile_scores(params,linear):
    w,b,u,c=params
    return 1/(1+np.exp(-(np.tanh(encode(np.arange(6561),linear)@w+b)@u+c)))


def batch(targets,order,prob,near,policy):
    # One row per independent world. Gather only selected entries.
    n=len(targets)
    idx=np.arange(n)
    used=np.zeros((n,441),bool)
    code=np.zeros((n,442),int)
    hit=np.zeros(n,bool)
    rank=np.zeros(441)
    rank[order]=np.arange(BUDGET,0,-1)
    for step in range(BUDGET):
        s=prob[code[:,:441]]
        if policy=='explore':
            # Retain a global search priority after local evidence weakens.
            s=np.where((rank>0)&(code[:,:441]==0),np.maximum(s,.018),s)
        pick=np.argmax(np.where(used,-1,s+rank*1.e-10),1)
        pick[~hit]=order[step]
        if policy=='fixed': pick[:]=order[step]
        assert not used[idx,pick].any()
        used[idx,pick]=True
        obs=targets[idx,pick]!=0
        hit|=obs
        code[idx[:,None],near[pick]]+=(1+obs[:,None])*POW[::-1]
    assert (used.sum(1)==BUDGET).all()
    return used


def measure(targets,used):
    truth=targets!=0
    hits=(used&truth).sum(1)
    return [len(targets),int((hits==truth.sum(1)).sum()),int(hits.sum()),int(truth.sum()),int((hits>0).sum())]


def worker(seed):
    src,test,hashes=source_cases()
    order,prior=fit(seed)
    joint=train(seed,src,True)
    single=train(seed,src,False)
    longer=train(seed,src,2)
    # Uniform spacing two avoids redundant early hits on width-two patches.
    grid=np.flatnonzero((P%2==0).all(1)&(np.abs(P)<=8).all(1))
    probes2=np.random.default_rng(seed+81).permutation(grid)[:BUDGET]
    long_score=compile_scores(longer,0)
    rng=np.random.default_rng(800000+seed)
    stats={}
    for kind in ('tiny','rect','ring','singleton','dual','clean'):
        examples=[]
        for _ in range(48):
            box=draw(rng,'rect' if kind=='rect' else 'tiny')
            change=mask(box,P)
            if kind=='ring':
                change=np.abs(P-rng.integers(-6,7,2)).max(1)==3
            if kind=='dual':
                change|=mask(draw(rng,'tiny'),P)
            if kind=='singleton': change=(P==box[0]).all(1)
            if kind=='clean': change[:]=False
            examples.append(change*int(rng.choice([-8,-1,2,9])))
        examples=np.array(examples)
        for mode,prob in [('old',prior),('single',compile_scores(single,0)),('joint',compile_scores(joint,0)),('explore',compile_scores(joint,0))]:
            used=batch(examples,order,prob,NEAR,mode)
            stats[kind+'/'+mode]=measure(examples,used)
        for mode,plan,prob in [('long',order,long_score),('grid2',probes2,long_score),('oldgrid2',probes2,prior)]:
            stats[kind+'/'+mode]=measure(examples,batch(examples,plan,prob,NEAR,mode))
    # Same distributed initial probes for all source comparisons.
    probes=np.linspace(0,440,BUDGET,dtype=int)
    for mode,prob in [('fixed',prior),('long',compile_scores(longer,1)),('old',prior),('single',compile_scores(single,0)),('joint',compile_scores(joint,1)),('explore',compile_scores(joint,1))]:
        used=batch(test,probes,prob,LINE,mode)
        stats['source/'+mode]=measure(test,used)
    return {'seed': seed,'stats': stats,'source_counts': [len(src),len(test)],'hashes': hashes if seed==33201 else None,
                'weights': [v.tolist() for v in longer] if seed==33201 else None}


if __name__=='__main__':
    with ProcessPoolExecutor(8) as pool:
        rows=list(pool.map(worker,range(33201,33217)))
    totals={k:np.sum([row['stats'][k] for row in rows],0).tolist() for k in rows[0]['stats']}
    print(rows[0]['source_counts'])
    for k,v in totals.items(): print(k,v)
    old=json.loads((ROOT/'test_local_state.json').read_text())['totals']
    for kind in ('tiny','rect','ring','singleton','dual','clean'):
        assert totals[kind+'/old'][1]==old[kind+'/memory'][1]
    weights=rows[0].pop('weights')
    (ROOT/'neural_weights.json').write_text(json.dumps({'seed': 33201,'steps': 1200,'params': weights}))
    Path(__file__).with_suffix('.json').write_text(json.dumps({
        'fields': ['episodes','exact','hits','total_positive','detected'],'totals': totals,'runs': rows}))
