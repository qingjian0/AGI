"""Streaming replay. Python 3, NumPy. Evaluation data never enters selection."""
import json
import numpy as np

def run(seed, cap, mode):
    rng=np.random.default_rng(seed)
    x=(np.arange(16)[:,None]>>np.arange(4))&1
    a,b,c,d=x.T
    y=np.array([a^b,a&b,a|c,(a+b+c)>=2,a^b^c,(a&b)^c],float)
    order=rng.permutation(6)
    X=np.column_stack((np.tile(x[:,rng.permutation(4)],(6,1)),np.repeat(np.eye(6),16,axis=0)))
    Y=y[order].ravel()
    W=rng.normal(0,.25,(10,24))
    v=rng.normal(0,.25,24)
    bias=np.zeros(24)
    out=0.
    draw=np.random.default_rng(500+seed)
    select=np.random.default_rng(900+seed)
    buf=np.array([],int)
    keys=select.random(96)
    history=[]
    coverage=[]
    def grad(ids):
        h=np.tanh(X[ids]@W+bias)
        e=1/(1+np.exp(-np.clip(h@v+out,-40,40)))-Y[ids]
        dh=e[:,None]*v*(1-h*h)
        return dh,h*e[:,None],e
    for t in range(6):
        cur=np.arange(16*t,16*t+16)
        for step in range(220):
            ids=draw.choice(cur,8)
            if t and step%2==0:
                ids=np.r_[ids,draw.choice(buf,8)]
            dh,dv,e=grad(ids)
            W-=.18*(X[ids].T@dh)/len(ids)
            bias-=.18*dh.mean(0)
            v-=.18*dv.mean(0)
            out-=.18*e.mean()
        end=16*(t+1)
        pred=np.tanh(X[:end]@W+bias)@v+out>0
        history.append((pred==Y[:end]).reshape(-1,16).mean(1).tolist())
        pool=np.r_[buf,cur]
        score=keys[pool]
        if 'risk' in mode:
            dh,dv,e=grad(pool)
            g=np.column_stack(((X[pool,:,None]*dh[:,None,:]).reshape(len(pool),-1),dh,dv,e))
            ref=g[-16:].mean(0)
            score=-(g@ref)/(np.linalg.norm(g,axis=1)*np.linalg.norm(ref)+1e-12)
        ranked=pool[np.argsort(-score)]
        if 'balanced' in mode:
            # Round-robin by task, random task order for remainder slots.
            groups=[ranked[ranked//16==i] for i in select.permutation(t+1)]
            ranked=np.array([g[k] for k in range(16) for g in groups if k<len(g)])
        buf=ranked[:cap]
        assert len(set(buf))==min(cap,end) and set(buf)<=set(pool)
        coverage.append(len(set(buf//16)))
    def metrics(n):
        last=history[n-1]
        return [float(np.mean(last)),float(np.mean([max(row[i] for row in history[i:n])-last[i] for i in range(n-1)])),coverage[n-2]]
    return dict(history=history,order=order.tolist(),three=metrics(3),six=metrics(6))

if __name__=='__main__':
    data={}
    for cap in (6,12,24):
        for mode in ('random','balanced','risk','balanced_risk'):
            runs=[run(s,cap,mode) for s in range(10)]
            means={k:np.mean([r[k] for r in runs],0).tolist() for k in ('three','six')}
            print(cap,mode,np.round(list(means.values()),4).tolist())
            data[f'{cap}_{mode}']=dict(means=means,runs=runs)
    with open('native_cognition_135_results.json','w') as f:
        json.dump(dict(columns=['accuracy','forgetting','tasks_in_buffer_before_last'],seeds=list(range(10)),data=data),f,indent=2)
