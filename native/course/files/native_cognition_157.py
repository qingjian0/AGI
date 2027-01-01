"""Learn temporal evidence weights from simulated next-state feedback. Python + NumPy."""
import numpy as np,json
N=32
L=8
def stream(r,n,p,e):
    # One row per independent memory slot. Entries newest first on return.
    y=r.integers(N,size=n)
    obs=[]
    for _ in range(L):
        y=(y+(r.random(n)<p)*r.integers(1,N,size=n))%N
        obs.append((y+(r.random(n)<e)*r.integers(1,N,size=n))%N)
    return np.stack(obs[::-1],1),y

def scores(x,w):
    z=np.zeros((len(x),N))
    for t in range(L): z[np.arange(len(x)),x[:,t]]+=w[t]
    return z

def train(r):
    w=np.zeros(L)
    for step in range(1200):
        x,y=stream(r,256,.08,.20)
        z=scores(x,w)
        prob=np.exp(z-z.max(1,keepdims=True))
        prob/=prob.sum(1,keepdims=True)
        grad=((x==y[:,None])-np.take_along_axis(prob,x,1)).mean(0)
        w+=.35*grad
    return w

def predict(x,w):
    s=scores(x,w)
    # newest tied candidate wins
    return x[np.arange(len(x)),np.take_along_axis(s,x,1).argmax(1)]

def run(seed):
    r=np.random.default_rng(seed)
    w=train(r)
    x,y=stream(r,8192,.08,.20)
    alpha=max(np.arange(.05,1.01,.05),key=lambda a:(predict(x,a**np.arange(L))==y).mean())
    methods=dict(last=np.eye(L)[0],vote=np.ones(L),decay=alpha**np.arange(L),learned=w)
    result={}; choices={}
    for name,p,e in [('same',.08,.20),('stable',0,.35),('fast',.4,.05),('clean',.08,0)]:
        x,y=stream(r,1024*N,p,e)
        assert np.array_equal(predict(x,methods['last']),x[:,0])
        def path(edges):
            v=np.tile(np.arange(N),(1024,1))
            for _ in range(8): v=np.take_along_axis(edges.reshape(-1,N),v,1)
            return v
        target=path(y)
        result[name]={}
        cx,cy=stream(np.random.default_rng(7000+seed*10+len(result)),128,p,e)
        chosen=max(methods,key=lambda m:(predict(cx,methods[m])==cy).mean())
        for key,a in methods.items():
            h=predict(x,a)
            result[name][key]=[(h==y).mean(),(path(h)==target).mean()]
        result[name]["selected"]=result[name][chosen]
        choices[name]=chosen
    return dict(choices=choices,seed=seed,weights=w.tolist(),alpha=alpha,results=result)
if __name__=='__main__':
    rows=[run(i) for i in range(5)]
    avg={k:{m:np.mean([r['results'][k][m] for r in rows],0).tolist() for m in d} for k,d in rows[0]['results'].items()}
    weights=np.mean([r['weights'] for r in rows],0).tolist()
    print(weights,avg)
    with open('native_cognition_157_results.json','w') as f:
        json.dump(dict(metrics=['edge_accuracy','eight_hop_endpoint_accuracy'],mean=avg,mean_weights_newest_first=weights,runs=rows),f,indent=2)
