"""PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 python -m experiments.binding_execution.byte_rank
Learn byte-level retrieval from last-write indices. Boundaries, query roles,
aligned comparison, chronology and the previous decimal executor are supplied.
"""
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .run import Quad, build, decimal, score, signed_cell


def train(seed):
    rng=np.random.default_rng(seed)
    # Only a..p, lengths 1..3. No explicit byte or identifier equality feature.
    n=4096
    names=rng.integers(97,113,(n,4,3))
    names[np.arange(3)>=rng.integers(1,4,(n,4,1))]=0
    ids=rng.integers(4,size=(n,8))
    keys=names[np.arange(n)[:,None],ids]
    q=keys[np.arange(n),rng.integers(8,size=n)]
    target=7-(keys[:,::-1]==q[:,None]).all(-1).argmax(1)
    bits=np.unpackbits(np.arange(128,dtype=np.uint8)[:,None],axis=1).astype(float)
    diff=np.abs(bits[keys]-bits[q[:,None]]).sum(2)
    pos=np.broadcast_to(np.arange(8)[None,:,None]/8,(n,8,1))
    x=np.concatenate([diff,pos],axis=-1)
    # A second ranker with learned pair-specific costs, no bit sharing.
    idx=keys*128+q[:,None]
    w=np.zeros(9)
    pair=np.zeros(128**2)
    age=0.
    for _ in range(120):
        for mode,s in enumerate((x@w,pair[idx].sum(-1)+age*pos[:,:,0])):
            prob=np.exp(s-s.max(1,keepdims=True))
            g=-prob/prob.sum(1,keepdims=True)
            g[np.arange(n),target]+=1
            if mode:
                pair+=30*np.bincount(idx.ravel(),np.repeat(g.ravel(),3),minlength=pair.size)/n
                age+=2*(g*pos[:,:,0]).sum()/n
            else:
                w+=2*np.einsum('ij,ijk->k',g,x)/n
    cost=np.abs(bits[:,None]-bits[None,:])@w[:8]
    # Hard negatives from the training alphabet only, same last-write labels.
    base=rng.integers(97,113,n)
    mask=1<<rng.integers(0,5,n)
    alt=base^mask
    valid=(alt>=97)&(alt<=112)
    alt[~valid]=97
    bank=np.stack([base,alt],1)
    hard=bank[np.arange(n)[:,None],ids%2]
    query=hard[np.arange(n),rng.integers(8,size=n)]
    last=7-(hard[:,::-1]==query[:,None]).argmax(1)
    hx=np.concatenate([np.abs(bits[hard]-bits[query[:,None]]),pos],axis=-1)
    z=w.copy()
    for _ in range(160):
        scores=hx@z
        scores[np.arange(n),last]-=0.25
        wrong=scores.argmax(1)
        z+=4*(hx[np.arange(n),last]-hx[np.arange(n),wrong]).mean(0)
    tuned=np.abs(bits[:,None]-bits[None,:])@z[:8]
    # Identical optimization budget for random and hard examples.
    control=w.copy()
    shared=np.array([w[:5].mean(),w[-1]])
    pooled=np.stack([hx[:,:,:8].sum(2),hx[:,:,8]],axis=2)
    for design,label,param in [(x,target,control),(pooled,last,shared)]:
        for _ in range(160):
            scores=design@param
            scores[np.arange(n),label]-=.25
            wrong=scores.argmax(1)
            param+=4*(design[np.arange(n),label]-design[np.arange(n),wrong]).mean(0)
    # Extra training examples: first write vs one-bit distractor 63 slots later,
    # and last vs first write of the same name. Pairwise margin descent.
    robust=shared.copy()
    delta=np.array([[-1.,-63/64],[0.,63/64]])
    for _ in range(32):
        robust+=.25*delta[delta@robust<.5].sum(0)
    robust_cost=np.abs(bits[:,None]-bits[None,:]).sum(-1)*robust[0]
    shared_cost=np.abs(bits[:,None]-bits[None,:]).sum(-1)*shared[0]
    random_cost=np.abs(bits[:,None]-bits[None,:])@control[:8]
    return [(robust_cost,robust[-1]),(shared_cost,shared[-1]),(random_cost,control[-1]),(tuned,z[-1]),(cost,w[-1]),(pair.reshape(128,128),age),(cost,0.)],[w.tolist(),z.tolist(),control.tolist(),shared.tolist(),robust.tolist()]


def rename(q,panel):
    old=re.findall(rb'[a-z]+',q.prompts[0].splitlines()[-1])
    names=list(dict.fromkeys(re.findall(rb'[a-z]+',q.prompts[0])))
    if panel=='alias':
        new=[b'aaaaaaaaaaaa'+c for c in (b'a',b'b',b'c',b'd')]
    elif panel=='prefix':
        new=[b'a'*i for i in (12,13,14,15)]
    elif panel=='unseen':
        new=[b'qrstuvwxyz'+c for c in (b'q',b'r',b's',b't')]
    else:
        return q
    # Rotate labels independently of assignment position.
    k=int(re.search(rb'\d+',q.prompts[0]).group())%4
    mapping=dict(zip(names,new[k:]+new[:k]))
    assert old[0] in mapping and len(mapping)==4
    return Quad(tuple(re.sub(rb'[a-z]+',lambda m:mapping[m[0]],p) for p in q.prompts),q.answers)


def retrieve(prompt,models):
    *lines,expr=prompt.splitlines()
    keys=[line.split()[0] for line in lines]
    words=re.findall(rb'[a-z]+',expr)
    queries=[words[0],words[-1]]
    width=max(map(len,keys))
    x=np.frombuffer(b''.join(k.ljust(width,b'\0') for k in keys+queries),np.uint8).reshape(-1,width)
    order=np.arange(len(keys))/len(keys)
    return [np.argmax(cost[x[-2:,None,:],x[None,:-2,:]].sum(-1)+age*order,axis=1)
            for cost,age in models]+[[len(keys)-1-keys[::-1].index(k) for k in queries]]


def execute(vals,indices,square,table):
    a,b=(vals[i] for i in indices)
    if square:
        result=b
        for _ in range(a):
            result=decimal(result,a,0,table)
    else:
        result=(-1 if a<b else 1)*decimal(max(a,b),min(a,b),1,table)
    return f'{result}\n'.encode()


def worker(seed):
    models,w=train(seed)
    table=signed_cell()
    out={}
    for i,f in enumerate(('sub','square_add')):
        for j,panel in enumerate(('short','renamed','overwritten','alias','prefix','unseen')):
            data=build(400000+seed*20+i*6+j,f,panel if j<3 else 'overwritten',48)
            counts=np.zeros((8,3),int)
            for original in data:
                q=rename(original,panel)
                # Only values change in these interventions. Cache addresses only.
                reads=retrieve(q.prompts[0],models)
                values=[[int(line.split()[-1]) for line in p.splitlines()[:-1]] for p in q.prompts]
                for m,indices in enumerate(reads):
                    predictions=[execute(vals,indices,i,table) for vals in values]
                    s=score(q,predictions)
                    counts[m]+=[int(np.array_equal(indices,reads[-1])),s['strict'],s['exact']]
            assert counts[-1].tolist()==[48,48,192]
            out[f+'/'+panel]=counts.tolist()
    stress={}
    for length in (8,128,4096):
        lines=[b"q = 11",b"y = 12"]+[b"z = 13"]*(length-3)+[b"s = 14"]
        reads=retrieve(b"\n".join(lines+[b"q-y => "]),models)
        stress[str(length)]=[int(list(v)==[0,1]) for v in reads]
    return {'seed': seed,'weights': w,'counts': out,'stress': stress}


if __name__=='__main__':
    with ProcessPoolExecutor(8) as pool:
        runs=list(pool.map(worker,range(2101,2117)))
    totals={k:np.sum([r['counts'][k] for r in runs],0).tolist() for k in runs[0]['counts']}
    report={'models': ['endpoint_margin','shared_hard','random_margin','hard_negative','bit_distance','byte_pairs','no_order','explicit'],
                'metrics': ['both_addresses','strict','exact'],'totals': totals,'runs': runs}
    print({k:[a[1] for a in v] for k,v in totals.items()})
    Path(__file__).with_name('byte_rank.json').write_text(json.dumps(report))
