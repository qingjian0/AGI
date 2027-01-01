"""Online association and composition. Python 3 + numpy."""
import numpy as np
import json

def trial(seed,d,method):
    rng=np.random.default_rng(seed)
    n=32
    order=rng.permutation(n)
    y=np.empty(n,int)
    y[order]=np.roll(order,-1)
    seq=rng.permutation(n)
    X=rng.normal(size=(d,n))
    X/=np.linalg.norm(X,axis=0)
    if method=='orthogonal':
        X=np.eye(n)
    W=np.zeros((len(X),len(X)))
    P=np.eye(len(X))
    skipped=0
    for j,i in enumerate(seq):
        a=X[:,i]
        z=P@a if method=='protected' else a
        if z@a<1e-10:
            skipped+=1
            continue
        W+=np.outer(X[:,y[i]]-W@a,z)/(z@a)
        if method=='protected':
            P-=np.outer(z,z)/(z@a)
        assert np.allclose(W@a,X[:,y[i]],atol=1e-7)
    h=X.copy()
    truth=np.arange(n)
    out={'skipped':skipped}
    for k in range(1,9):
        h=W@h
        truth=y[truth]
        correct=(X.T@h).argmax(0)==truth
        if k==1:
            out['first16']=float(correct[seq[:16]].mean())
            out['last16']=float(correct[seq[16:]].mean())
        if k in (1,2,4,8):
            out[str(k)]=float(correct.mean())
    return out

if __name__=='__main__':
    results={}
    for d in (16,32,64):
        for m in ('plain','protected','orthogonal'):
            if m=='orthogonal' and d!=32:
                continue
            rows=[trial(s,d,m) for s in range(100)]
            means={k:float(np.mean([r[k] for r in rows])) for k in rows[0]}
            print(d,m,means)
            results[f'{d}_{m}']=dict(means=means,runs=rows)
    with open('native_cognition_148_results.json','w') as f:
        json.dump(dict(seeds=list(range(100)),nodes=32,results=results),f,indent=2)
