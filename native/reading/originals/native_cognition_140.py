"""Imitate the Bayesian retesting policy with a small neural network."""
import json
import numpy as np

def features(count, total):
    ll = (2*count-total)*np.log(9)
    # Posterior normalization uses the 17 hypotheses of lesson 139.
    weights = ll-np.log(16)
    norm = np.logaddexp(0,np.logaddexp.reduce(weights,axis=1,keepdims=True))
    q = np.exp(weights-norm)
    f = np.stack([ll/10,total/20,np.broadcast_to(norm,ll.shape)/10,
                  np.broadcast_to(ll.max(1,keepdims=True),ll.shape)/10],axis=-1)
    return f,q*(1-q)

def train(seed):
    r=np.random.default_rng(seed)
    total=r.integers(0,15,(12000,16))
    latent=np.zeros_like(total)
    ids=r.integers(0,16,len(total))
    latent[np.arange(len(total)),ids]=r.random(len(total))<.5
    count=r.binomial(total,np.where(latent,.9,.1))
    f,y=features(count,total)
    X=f.reshape(-1,4); y=y.ravel()
    W=r.normal(0,.2,(4,32)); b=np.zeros(32)
    v=r.normal(0,.1,32); c=0.
    for _ in range(2500):
        ix=r.integers(len(X),size=256)
        h=np.tanh(X[ix]@W+b)
        e=((h@v+c)-y[ix])/len(ix)
        dh=e[:,None]*v*(1-h*h)
        dW,db,dv,dc=X[ix].T@dh,dh.sum(0),h.T@e,e.sum()
        W-=.03*dW; b-=.03*db; v-=.03*dv; c-=.03*dc
    return lambda f: np.tanh(f@W+b)@v+c

def evaluate(seed,budget,policy):
    r=np.random.default_rng(seed)
    n=3000; rows=np.arange(n)
    truth=r.integers(-1,16,n)
    truth[r.random(n)<.46]=-1
    latent=(np.arange(16)[None,:]==truth[:,None])
    count=np.zeros((n,16),int); total=np.zeros_like(count)
    for step in range(budget):
        f,info=features(count,total)
        score=info if policy is None else policy(f)
        idx=(score+r.random(score.shape)*1e-10).argmax(1)
        y=latent[rows,idx] ^ (r.random(n)<.1)
        count[rows,idx]+=y
        total[rows,idx]+=1
    ll=(2*count-total)*np.log(9)-np.log(16)
    detect=np.logaddexp.reduce(ll,axis=1)>0
    loc=ll.argmax(1)
    return dict(detection=float(detect[truth>=0].mean()),
        false_alarm=float(detect[truth<0].mean()),
        location=float((detect & (loc==truth))[truth>=0].mean()))

if __name__=='__main__':
    results={}
    for seed in range(5):
        net=train(seed)
        for budget in (16,48,112):
            for name,policy in [('bayes',None),('neural',net)]:
                results.setdefault(f'{budget}_{name}',[]).append(evaluate(500+seed,budget,policy))
    means={k:{m:float(np.mean([v[m] for v in vs])) for m in vs[0]}
           for k,vs in results.items()}
    with open('native_cognition_140_results.json','w') as f:
        json.dump(dict(means=means,runs=results),f,indent=2)
    print(json.dumps(means,indent=2))
