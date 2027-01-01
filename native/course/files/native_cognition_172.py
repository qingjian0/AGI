"""One hidden conjunction. Generate supersets when all old models fit poorly."""
import numpy as np,itertools,json
def masks(k):
    return sorted(sum(1<<j for j in s) for s in itertools.combinations(range(6),k))
pairs=masks(2)
def extend(group):
    return sorted({a|(1<<j) for a in group for j in range(6) if not a&(1<<j)})
triples=extend(pairs)
H=np.array(pairs+triples)
A=np.array(sum([masks(i) for i in range(2,6)],[]))
cost=np.array([int(a).bit_count() for a in A])
F=((A[:,None]&H)==H).astype(float)
def simulate(truth,u,mode,budget,noise):
    n=len(truth);left=np.full(n,budget);err=np.zeros((n,len(H)))
    expanded=np.full(n,mode=='all');when=np.zeros(n)
    for t in range(budget//2):
        j=np.flatnonzero(left>=2)
        if not len(j):break
        if mode=='compare':
            likelihood=9.**(-err[j])
            expanded[j]|=likelihood[:,15:].mean(1)>5*likelihood[:,:15].mean(1)
        if mode=='adaptive':
            # One-sided conflict score under assumed 10% noise
            alarm=(err[j,:15].min(1)>.1*t+1.5*np.sqrt(.09*t))&(t>=5)
            ids=j[alarm&~expanded[j]]
            expanded[ids]=True;when[ids]=t
        p=9.**(-err[j]);p[:,15:]*=expanded[j,None];p/=p.sum(1,keepdims=True)
        q=.1+.8*(p@F.T)
        gain=(-q*np.log2(q)-(1-q)*np.log2(1-q)-.4689955935892812)/cost
        gain[cost>left[j,None]]=-np.inf
        a=gain.argmax(1)
        y=((A[a]&truth[j])==truth[j])^(u[j,t]<noise)
        err[j]+=(F[a]!=y[:,None])
        left[j]-=cost[a]
    assert left.min()>=0
    p=9.**(-err);p[:,15:]*=expanded[:,None];p/=p.sum(1,keepdims=True)
    pred=H[p.argmax(1)]
    return [(pred==truth).mean(),expanded.mean(),(pred[:,None]==triples).any(1).mean(),
            ((pred!=truth)&(p.max(1)>=.95)).mean(),(budget-left).mean()]
def run(seed):
    r=np.random.default_rng(seed);out={}
    for k in [2,3,4]:
        truth=r.choice(masks(k),500);u=r.random((500,48))
        for b,e in [(48,.1),(96,.1),(96,.2)]:
            for mode in ['fixed','adaptive','all','compare']:
                out[f'{k}/{b}/{e}/{mode}']=simulate(truth,u,mode,b,e)
    return out
if __name__=='__main__':
    raw=[run(i) for i in range(5)]
    mean={k:np.mean([r[k] for r in raw],0).tolist() for k in raw[0]}
    for k,v in mean.items():
        if 'compare' in k or ('/0.1/' in k and not k.startswith('4')):print(k,np.round(v,4))
    with open('native_cognition_172_results.json','w') as f:
        json.dump(dict(columns=['exact','expanded','triple_selected','wrong_confident','cost'],seeds=list(range(5)),mean=mean,raw=raw),f,indent=2)
