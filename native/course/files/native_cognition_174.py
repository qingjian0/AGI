"""Run with Python+NumPy. Exact function recovery and independent rejection test."""
import numpy as np,itertools,json
x=((np.arange(16)[:,None]>>np.arange(4))&1).astype(bool)
families={}
for k in (2,3,4):
    for ids in itertools.combinations(range(4),k):
        s=x[:,ids].sum(1)
        for name,f in [('AND',s==k),('OR',s>0),('XOR',s%2==1)]:
            families.setdefault(name,[]).append(f)
        for j in range(2,k): families.setdefault('threshold',[]).append(s>=j)
families['NOT']=list(~x.T)
families['mixed']=[(x[:,a]&x[:,b])|x[:,c] for a,b,c in itertools.permutations(range(4),3)]
families={k:np.unique(v,axis=0) for k,v in families.items()}
F=np.concatenate(list(families.values()))
assert len(np.unique(F,axis=0))==len(F)
families['unknown']=np.unique([(x[:,a]^x[:,b])|x[:,c] for a,b,c in itertools.permutations(range(4),3)],axis=0)
assert not any(np.any(np.all(F==f,1)) for f in families['unknown'])
def run(seed):
    r=np.random.default_rng(seed);N=200
    y=np.concatenate([v[r.integers(len(v),size=N)] for v in families.values()])
    n=len(y);i=np.arange(n)
    noise=r.random((24,n))<.1
    check=r.integers(16,size=(n,32));obs=y[i[:,None],check]^(r.random(check.shape)<.1)
    results={}
    for mode in ['remove','random','gain']:
        p=np.ones((n,len(F)))/len(F)
        for t in range(24):
            if mode=='remove': a=np.full(n,15-(1<<(t%4)))
            elif mode=='random': a=r.integers(16,size=n)
            else: a=np.abs(p@F-.5).argmin(1)
            z=y[i,a]^noise[t]
            p*=np.where(F[:,a].T==z[:,None],.9,.1)
            p/=p.sum(1,keepdims=True)
        h=F[p.argmax(1)]
        exact=(h==y).all(1)
        err=(h[i[:,None],check]!=obs).sum(1)
        results[mode]=np.stack([exact,err>=8,exact&(err<8),(p.max(1)>.95)&~exact,err>=6,err>=10],1).reshape(len(families),N,6).mean(1).tolist()
    return results
if __name__=='__main__':
    rows=[run(s) for s in range(5)]
    mean={k:np.mean([r[k] for r in rows],0).tolist() for k in rows[0]}
    print(len(F),list(families))
    for m,v in mean.items():print(m,np.array(v))
    with open('native_cognition_174_results.json','w') as f:json.dump(dict(families=list(families),columns=['exact','reject8','exact_accepted','confident_wrong_before_check','reject6','reject10'],seeds=list(range(5)),mean=mean,raw=rows),f,indent=2)
