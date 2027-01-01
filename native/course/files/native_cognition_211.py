"""Python 3 + NumPy. Fixed random event features, fitted query readout."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,json
Q=np.array([[1,0,0],[0,1,0],[0,0,1],[1,1,0],[1,0,1],[0,1,1],[1,1,1]],float)
def sample(r,k,n):
    a=r.integers(1,21,k)
    x=r.integers(1,10,(k,n))*r.choice([-1,1],(k,n))
    # Only supervision and evaluation use the following aggregates.
    y=np.c_[a,(x.clip(min=0)).sum(1),(x.clip(max=0)).sum(1)]@Q.T
    return a,x,y
def state(a,x,w,mode):
    # First position has its own slot. Stream remaining events in blocks.
    h=np.zeros((len(a),len(w)))
    for block in np.array_split(x,max(1,x.shape[1]//100),axis=1):
        z=block[:,:,None]*w
        if mode!='linear':np.maximum(z,0,out=z)
        h+=z.sum(1)
    return np.c_[a,h]
def run(seed):
    r=np.random.default_rng(21100+seed)
    w=r.normal(size=12)
    q=Q[:,r.permutation(3)]
    train=sample(r,1024,6)
    out=dict(w=w.tolist(),q=q.tolist())
    for mode in ['linear','relu']:
        a,x,y=train
        h=state(a,x,w,mode)
        B=np.linalg.lstsq(h,y[:,:5],rcond=None)[0]@np.linalg.pinv(q[:5].T)
        out[mode]=dict(B=B.tolist())
    for n in (6,60,600,6000):
        a,x,y=sample(r,256,n)
        for mode in ['linear','relu']:
            pred=state(a,x,w,mode)@out[mode]['B']@q.T
            ok=np.rint(pred)==y
            out[mode][n]=[ok[:,:5].mean(),ok[:,5].mean(),ok[:,6].mean(),ok.all(1).mean(),float(abs(pred-y).max())]
    # Same net change, different gains/losses. Swap order too.
    a=np.array([10]*3);x=np.array([[5,-3],[9,-7],[-3,5]])
    for mode in ['linear','relu']:
        out[mode]['probe']=(state(a,x,w,mode)@out[mode]['B']@q.T).round(8).tolist()
    return out
runs=[run(i) for i in range(10)]
mean={m:{n:np.mean([o[m][n] for o in runs],0).tolist() for n in (6,60,600,6000)} for m in ['linear','relu']}
print(mean,runs[0]['relu']['probe'])
print(max(o['relu'][6000][-1] for o in runs))
with open('native_cognition_211_results.json','w') as f:
    json.dump(dict(columns=['seen','net','final','all7','max_abs_error'],mean=mean,runs=runs),f,indent=2)
