"""Python + NumPy. Hold out complete operation/attribute bindings."""
import itertools,json
import numpy as np
X=(np.arange(64)[:,None]>>np.arange(6))&1
pairs=list(itertools.combinations(range(6),2))
goals=[(i,j,k) for i,j in pairs for k in range(3)]
Y=np.array([op(X[:,i],X[:,j]) for i,j,k in goals
            for op in [(np.bitwise_xor,np.bitwise_and,np.bitwise_or)[k]]])
assert len(np.unique(Y,axis=0))==45

def fit(x,y,r):
    W=r.normal(0,.25,(x.shape[1],64))
    b=np.zeros(64)
    v=r.normal(0,.2,64)
    c=np.zeros(1)
    params=[W,b,v,c]
    m=[np.zeros_like(p) for p in params]
    u=[np.zeros_like(p) for p in params]
    for step in range(1,1501):
        ids=r.integers(len(x),size=128)
        h=np.tanh(x[ids]@W+b)
        e=(1/(1+np.exp(-np.clip(h@v+c,-40,40)))-y[ids])/len(ids)
        g=e[:,None]*v*(1-h*h)
        for i,(p,d) in enumerate(zip(params,[x[ids].T@g,g.sum(0),h.T@e,e.sum()])):
            m[i]=.9*m[i]+.1*d
            u[i]=.999*u[i]+.001*d*d
            p-=.005*m[i]/(1-.9**step)/(np.sqrt(u[i]/(1-.999**step))+1e-8)
    return lambda z:np.tanh(z@W+b)@v+c>=0

def run(seed):
    r=np.random.default_rng(seed)
    test=3*np.arange(15)+r.permutation(np.arange(15)%3)
    train=np.setdiff1d(np.arange(45),test)
    out={'held_out':test.tolist()}
    for mode in ('id','description','routed'):
        features=[]
        for t,(i,j,k) in enumerate(goals):
            op=np.eye(3)[k]
            desc=np.r_[np.eye(6)[i]+np.eye(6)[j],op]
            z=np.eye(45)[t] if mode=='id' else (op if mode=='routed' else desc)
            inputs=X[:,[i,j]] if mode=='routed' else X
            features.append(np.column_stack([2*inputs-1,np.tile(z,(64,1))]))
        F=np.array(features)
        net=fit(F[train].reshape(-1,F.shape[-1]),Y[train].ravel(),np.random.default_rng(seed))
        correct=net(F)==Y
        out[mode]=dict(train=float(correct[train].mean()),test=float(correct[test].mean()),
                       exact=float(correct[test].all(1).mean()))
    # Independent symbolic baseline: all 45 candidates supplied, no task ID.
    orders=r.random((15,100,64)).argsort(2)
    for n in (4,8,16):
        scores=[]
        for t,perms in zip(test,orders):
            for perm in perms:
                a,b=perm[:n],perm[n:]
                candidates=np.flatnonzero((Y[:,a]==Y[t,a]).all(1))
                pred=r.choice(candidates)
                scores.append([(Y[pred,b]==Y[t,b]).mean(),pred==t])
        out[str(n)]=dict(zip(('test','exact'),np.mean(scores,0).tolist()))
    return out

if __name__=='__main__':
    runs=[run(s) for s in range(10)]
    means={k:{m:float(np.mean([a[k][m] for a in runs])) for m in runs[0][k]}
           for k in runs[0] if k!='held_out'}
    print(means)
    with open('native_cognition_154_results.json','w') as f:
        json.dump(dict(goals=goals,operations=['XOR','AND','OR'],means=means,runs=runs),f,indent=2)
