"""NumPy CPU. Structured queries select initial balance, gains, signed losses."""
import numpy as np,json
Q=np.array([[1,0,0],[0,1,0],[0,0,1],[1,1,0],[1,0,1],[0,1,1],[1,1,1]],float)
def data(r,n,k):
    a=r.integers(1,21,k)
    x=r.integers(1,10,(k,n))*r.choice([-1,1],(k,n))
    h=np.stack([a,np.maximum(x,0).sum(1),np.minimum(x,0).sum(1)],1)
    return h
def train(seed,mode):
    r=np.random.default_rng(seed)
    perm=np.random.default_rng(910+seed).permutation(3)
    f=np.eye(7) if mode=='lookup' else Q[:,perm]
    w=r.uniform(0,.1,(f.shape[1],3))
    m=v=0
    for t in range(1,1201):
        h=data(r,6,128)/20
        b=f[:5]
        e=h@(b@w).T-h@Q[:5].T
        g=b.T@e.T@h/e.size
        if mode=='bounded' and t>800:g+=.001*(1-2*w)
        m=.9*m+.1*g;v=.999*v+.001*g*g
        w-=.015*m/(1-.9**t)/(np.sqrt(v/(1-.999**t))+1e-8)
        if mode=='bounded':w=np.clip(w,0,1)
    return f@w,perm
runs=[]
for seed in range(10):
    models={s:train(seed,s)[0] for s in ['lookup','shared','bounded']}
    r=np.random.default_rng(21000+seed)
    out={s:{'routes':w.tolist()} for s,w in models.items()}
    for n in (6,60,600,6000):
        h=np.vstack([data(r,n,64) for i in range(8)])
        y=h@Q.T
        for s,w in models.items():
            pred=h@w.T
            ok=np.rint(pred)==y
            out[s][n]=[ok[:,:5].mean(),ok[:,5].mean(),ok[:,6].mean(),ok.all(1).mean(),abs(pred[:,5:]-y[:,5:]).mean()]
    out["query_permutation"]=np.random.default_rng(910+seed).permutation(3).tolist()
    runs.append(out)
mean={s:{n:np.mean([o[s][n] for o in runs],0).tolist() for n in (6,60,600,6000)} for s in models}
print(mean)
print(runs[0]['bounded']['routes'])
json.dump(dict(queries=Q.tolist(),train_indices=list(range(5)),columns=['seen','net','final','all7','heldout_MAE_before_rounding'],mean=mean,runs=runs),open('native_cognition_210_results.json','w'),indent=2)
