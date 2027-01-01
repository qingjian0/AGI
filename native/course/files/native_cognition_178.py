"""Python standard library. Count candidate checks, including retrieval."""
import random,json,statistics,time
from collections import Counter
V=[sum(((j>>i)&1)<<j for j in range(16)) for i in range(4)]
M=65535
ops={'and':lambda a,b:a&b,'or':lambda a,b:a|b,'xor':lambda a,b:a^b,
     'nand':lambda a,b:M^(a&b),'eq':lambda a,b:M^(a^b),'nor':lambda a,b:M^(a|b)}
extra=list(ops)[2:]
def build(keys):
    layers=[dict.fromkeys(V,'base')];seen=set(V);attempts=0
    for n in range(1,4):
        d={}
        def add(z,k):
            nonlocal attempts
            attempts+=1
            if z not in seen:d.setdefault(z,k)
        for a,k in layers[-1].items():add(M^a,k)
        for i in range((n-1)//2+1):
            for a,u in layers[i].items():
                for b,v in layers[n-1-i].items():
                    for k in ['and','or']+keys:
                        add(ops[k](a,b),k if k in extra else u if u!='base' else v)
        seen.update(d);layers.append(d)
    return [(z,k) for d in layers for z,k in d.items()],attempts
import numpy as np
Z=np.array([z for z,_ in build(extra)[0]])
T=((Z[:,None]>>np.arange(16))&1).astype(np.int8)
def cases(r,pool,cache,n):
    idx=r.choice(pool,n);y=T[idx]
    order=r.random((n,16)).argsort(1)
    seen=order<12
    diff=((T[cache][None,:,:]!=y[:,None,:])&seen[:,None,:]).sum(2)
    pick=cache[diff.argmin(1)]
    X=np.column_stack([diff.min(1), (diff==0).sum(1),(diff==1).sum(1),diff.mean(1),
                       (seen*y).sum(1),((T[pick]!=y)&seen).sum(1)==0])
    actions=[];queries=[];checks=[]
    for row,i in enumerate(idx):
        mask=int(seen[row]@(1<<np.arange(16)))
        candidates=np.flatnonzero(((Z^Z[i])&mask)==0)
        first=candidates[0];q=0
        while len(candidates)>1 and q<2:
            j=np.argmin(abs(T[candidates].mean(0)-.5))
            candidates=candidates[T[candidates,j]==y[row,j]];q+=1
        actions.append([pick[row],first,candidates[0]])
        checks.append([32,33+first,32+len(Z)])
        queries.append([0,0,q])
    return X,(np.array(actions)==idx[:,None]),np.array(checks),np.array(queries)
def run(seed):
    r=np.random.default_rng(seed)
    cache=r.choice(len(Z),32,replace=False)
    rest=r.permutation(np.setdiff1d(np.arange(len(Z)),cache))
    train,test=np.array_split(rest,2)
    def mix(pool,n):
        return tuple(np.concatenate(z) for z in zip(cases(r,cache,cache,n),cases(r,pool,cache,n)))
    X,Y,C,Q=mix(train,2000)
    mu=X.mean(0);sd=X.std(0)+1e-6;X=(X-mu)/sd
    def reward(y,c,q):return y.astype(float)-.12*c/len(Z)-.06*q
    target=reward(Y,C,Q)
    W=r.normal(0,.3,(6,16));b=np.zeros(16);v=r.normal(0,.2,(16,3));d=np.zeros(3)
    for _ in range(1200):
        j=r.integers(len(X),size=128);h=np.tanh(X[j]@W+b)
        e=(h@v+d-target[j])/128;g=e@v.T*(1-h*h)
        W-=.05*X[j].T@g;b-=.05*g.sum(0);v-=.05*h.T@e;d-=.05*e.sum(0)
    X,Y,C,Q=mix(test,1000)
    pred=(np.tanh((X-mu)/sd@W+b)@v+d).argmax(1)
    out={}
    for name,a in [('cache',0),('search',1),('verify',2),('rule',np.where(X[:,0]==0,0,2)),('net',pred)]:
        j=np.arange(len(X));vals=np.stack([m[j,a] for m in [Y,C,Q,reward(Y,C,Q)]],1)
        out[name]=[s.mean(0).tolist() for s in [vals,vals[:1000],vals[1000:]]]
    out['choices']=np.bincount(pred,minlength=3)/len(X)
    return {k:np.asarray(v).tolist() for k,v in out.items()}
raw=[run(i) for i in range(5)]
avg={k:np.mean([row[k] for row in raw],0).tolist() for k in raw[0]}
print(len(Z),avg)
with open('native_cognition_178_results.json','w') as f:json.dump(dict(catalog=len(Z),columns=['exact','candidate_checks','queries','utility'],groups=['mixed','cached','heldout'],mean=avg,raw=raw),f,indent=2)
