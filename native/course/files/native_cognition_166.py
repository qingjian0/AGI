"""Fit a binary hidden Markov model from observations only. NumPy."""
import numpy as np,json
def sample(r,p,e,n=128,t=128):
    y=r.integers(0,2,n);xs=[];ys=[]
    for _ in range(t):
        y=y^(r.random(n)<p)
        ys.append(y.copy());xs.append(y^(r.random(n)<e))
    return np.array(xs),np.array(ys)
def filter_model(x,p,e):
    # Vectorized over candidate parameters and independent sequences.
    p=np.asarray(p)[:,None];e=np.asarray(e)[:,None]
    q=np.full((len(p),x.shape[1]),.5);ll=np.zeros(len(p));out=[]
    for z in x:
        q=p+(1-2*p)*q
        a=np.where(z,e,1-e);b=np.where(z,1-e,e)
        norm=(1-q)*a+q*b
        ll+=np.log(norm).sum(1)
        q=q*b/norm
        out.append(q.copy())
    return ll,np.array(out)
def run(seed):
    r=np.random.default_rng(seed)
    grid=np.array([(p,e) for p in np.arange(0,.501,.01) for e in np.arange(.01,.491,.01)])
    results={}
    for p,e in [(0,.3),(.03,.2),(.12,.1),(.35,.3),(.5,.1),(.1,.5)]:
        x,y=sample(r,p,e)
        ll,_=filter_model(x[:80],*grid.T)
        ph,eh=grid[ll.argmax()]
        test,truth=sample(r,p,e)
        _,q=filter_model(test,[ph],[eh])
        _,oracle=filter_model(test,[p],[e])
        results[f'{p}/{e}']=[ph,eh,float(((q[:,0]>.5)==truth).mean()),
           float(((oracle[:,0]>.5)==truth).mean())]
    # p=.5 or e=.5 yields independent fair observations for any other parameter.
    x=r.integers(0,2,(128,128))
    a,_=filter_model(x,[.5,.1],[.1,.5])
    assert np.allclose(a[0],a[1])
    return results
if __name__=='__main__':
    rows=[run(i) for i in range(5)]
    mean={k:np.mean([r[k] for r in rows],0).tolist() for k in rows[0]}
    print(json.dumps(mean,indent=2))
    with open('native_cognition_166_results.json','w') as f:
        json.dump(dict(columns=['estimated_p','estimated_e','filtered_accuracy','oracle_accuracy'],mean=mean,raw=rows),f,indent=2)
