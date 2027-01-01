"""Python 3 + NumPy. Run python3 native_cognition_207.py"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,json
def data(r,n,k):
    # Three keys interleaved. Within-key rank is sufficient for both questions.
    seq=r.choice([-1.,1.],(n,3,k))
    return seq.reshape(-1,k)
def score(y,p):
    return [float((p==y).mean()),float((p==y).all(1).mean())]
def run(seed,mode):
    r=np.random.default_rng(seed)
    g=np.random.default_rng(2070+seed)
    logits=np.array([-1.,1.])
    W=g.normal(0,.1,(2,2))
    m=[0,0];v=[0,0]
    def forward(x):
        d={'sum':np.ones(2),'recent':np.zeros(2),'dual':np.array([0.,1.]),'learned':1/(1+np.exp(-logits))}[mode]
        power=np.arange(x.shape[1]-1,-1,-1)[:,None]
        basis=d**power
        state=x@basis
        return state@W,state,x@(basis*power*(1-d)),d
    def target(x):return np.c_[x.sum(1)>0,x[:,-1]>0]
    for t in range(1,801):
        x=data(r,64,9)
        z,h,dh,d=forward(x)
        e=(1/(1+np.exp(-np.clip(z,-50,50)))-target(x))/len(x)
        for j,(param,grad) in enumerate([(W,h.T@e),(logits,((e@W.T)*dh).sum(0))]):
            if j and mode!='learned':continue
            m[j]=.9*m[j]+.1*grad;v[j]=.999*v[j]+.001*grad**2
            param-=.04*m[j]/(1-.9**t)/(np.sqrt(v[j]/(1-.999**t))+1e-8)
    if seed==0:weights[mode+'_W']=W;weights[mode+'_retention']=forward(x)[3]
    out={'retention':forward(x)[3].tolist()}
    for k in [9,33,129]:
        a=data(r,1000,k)
        b=np.take_along_axis(a,r.random(a.shape).argsort(1),1)
        assert np.array_equal(a.sum(1),b.sum(1))
        y=target(a);u=target(b);flip=y[:,1]!=u[:,1]
        for name,drop in ([('full',None),('no_fast',0),('no_slow',1)] if mode=='learned' else [('full',None)]):
            def predict(x):
                h=forward(x)[1]
                if drop is not None:h[:,drop]=0
                return h@W>0
            p=predict(a);q=predict(b)
            out[f'{k}_{name}']=[(p[:,0]==y[:,0]).mean(),(p[:,1]==y[:,1]).mean(),(p==y).all(1).mean(),(p[:,0]!=q[:,0]).mean(),((p[flip]==y[flip]).all(1)&(q[flip]==u[flip]).all(1)).mean(),(p==y).reshape(-1,6).all(1).mean()]
    for k in [9,33,129]:
        a=np.ones((1,k));a[:,(k+1)//2:]=-1
        pair=np.vstack([a,a[:,::-1]])
        out[str(k)+"_blocked_majority"]=(forward(pair)[0][:,0]>0).astype(float).tolist()
    xx=2*((np.arange(512)[:,None]>>np.arange(9))&1)-1
    out["exhaustive9"]=score(target(xx),forward(xx)[0]>0)
    return out
weights={}
raw={k:[run(i,k) for i in range(5)] for k in ['sum','recent','dual','learned']}
mean={k:{n:np.mean([s[n] for s in runs],0).tolist() for n in runs[0]} for k,runs in raw.items()}
for k,d in mean.items():
 for n,val in d.items():
    if 'full' in n or k=='learned':print(k,n,np.round(val,6))
np.savez('native_cognition_207_seed0.npz',**weights)
with open('native_cognition_207_results.json','w') as f:json.dump(dict(columns=['majority','last','joint_key','majority_flip','both_views_joint_on_last_change','all_three_keys'],mean=mean,raw=raw),f,indent=2)
