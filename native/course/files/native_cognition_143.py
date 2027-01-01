"""Learn the one-step information value for stopping retests."""
import json
import numpy as np

def entropy(p):
    p=np.clip(p,1e-12,1-1e-12)
    return -p*np.log(p)-(1-p)*np.log1p(-p)

def value(p0,q,noise):
    # Conditional distribution of the next observation under H0 and H1.
    alt=np.clip(1-p0,1e-10,1)
    y0=noise
    y1=noise+(1-2*noise)*np.clip(q/alt,0,1)
    py=p0*y0+alt*y1
    return entropy(py)-p0*entropy(y0)-alt*entropy(y1)

def train(seed):
    r=np.random.default_rng(seed)
    n=40000
    p0=r.uniform(0,1,n)
    q=(1-p0)*r.beta(.5,2,n)
    noise=r.uniform(.02,.45,n)
    X=np.column_stack([p0,q,noise])
    y=value(p0,q,noise)
    W=r.normal(0,.3,(3,48)); b=np.zeros(48)
    v=r.normal(0,.1,48); c=0.
    for _ in range(4000):
        ix=r.integers(n,size=256)
        h=np.tanh(X[ix]@W+b)
        e=(h@v+c-y[ix])/len(ix)
        dh=e[:,None]*v*(1-h*h)
        dW,db,dv,dc=X[ix].T@dh,dh.sum(0),h.T@e,e.sum()
        W-=.05*dW; b-=.05*db; v-=.05*dv; c-=.05*dc
    return lambda x: np.tanh(x@W+b)@v+c

def run(seed,noise,cost,net,method,n=2000):
    r=np.random.default_rng(seed)
    truth=r.integers(1,17,n)
    truth[r.random(n)<.5]=0
    H=np.vstack([np.zeros(16,int),np.eye(16,dtype=int)])
    lp=np.tile(np.log([.5]+[.5/16]*16),(n,1))
    used=np.zeros(n,int)
    active=np.ones(n,bool)
    for step in range(240):
        rows=np.flatnonzero(active)
        if not len(rows): break
        p=np.exp(lp[rows]-np.logaddexp.reduce(lp[rows],axis=1,keepdims=True))
        p0=np.broadcast_to(p[:,0,None],p[:,1:].shape)
        q=p[:,1:]
        if method=='neural':
            scores=net(np.stack([p0,q,np.full_like(q,noise)],axis=-1))
        else:
            scores=value(p0,q,noise)
        idx=(scores+r.random(scores.shape)*1e-12).argmax(1)
        if method=='fixed':
            stop=used[rows]>=48
        else:
            stop=scores.max(1)<=cost
        active[rows[stop]]=False
        rows,idx=rows[~stop],idx[~stop]
        y=H[truth[rows],idx] ^ (r.random(len(rows))<noise)
        agree=H[:,idx].T==y[:,None]
        lp[rows]+=np.where(agree,np.log1p(-noise),np.log(noise))
        used[rows]+=1
    pred=np.logaddexp.reduce(lp[:,1:],axis=1)>lp[:,0]
    error=float(np.mean(pred!=(truth>0)))
    return dict(error=error,observations=float(used.mean()),
        loss=error+cost*float(used.mean()),cap=float((used>=240).mean()))

if __name__=='__main__':
    runs={}
    for seed in range(5):
        net=train(seed)
        for noise in (.1,.25,.4):
            for cost in (.0005,.002):
                for method in ('fixed','analytic','neural'):
                    key=f'{noise}_{cost}_{method}'
                    runs.setdefault(key,[]).append(run(500+seed,noise,cost,net,method))
    means={k:{m:float(np.mean([r[m] for r in rs])) for m in rs[0]}
           for k,rs in runs.items()}
    with open('native_cognition_143_results.json','w') as f:
        json.dump(dict(means=means,runs=runs),f,indent=2)
    print(json.dumps(means,indent=2))
