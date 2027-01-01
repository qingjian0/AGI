"""NumPy. Fit residual extensions on train only, gate by paired validation loss."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,json
rules=[(0,0)]+[(t,b) for t in range(1,7) for b in (1,2,3)]
grid=[('hinge',float(t)) for t in np.arange(6.5,9.51,.25)]+[('wave',float(w)) for w in np.arange(.8,3.01,.05)]
def base(x):return np.array([x+2+b*np.maximum(x-t,0) for t,b in rules])
def features(x):
    return np.array([[np.maximum(x-t,0),0*x] if k=='hinge' else [np.sin(t*x),np.cos(t*x)] for k,t in grid])
x=np.arange(1.,11,.5)
v=x+.125
test=x+.25
far=np.arange(11.,15,.25)
A=features(x)
P=np.linalg.pinv(A)
def run(kind,seed):
    r=np.random.default_rng(seed)
    ids=np.tile(np.arange(19),20)
    n=len(ids); rows=np.arange(n)
    t=r.uniform(7,9,n)[:,None];w=r.uniform(1,2.8,n)[:,None];phase=r.uniform(0,6.28,n)[:,None]
    def truth(z):
        h=2*np.maximum(z-t,0) if kind in ('hinge','both') else 0
        amp={'wave':1.25,'both':1.25,'weak':.35}.get(kind,0)
        return base(z)[ids]+h+amp*np.sin(w*z+phase)
    def obs(z):return truth(z)+r.normal(size=(n,len(z)))*(2 if kind=='noise' else 1)
    y=obs(x)
    res=y[:,None,:]-base(x)
    loss=(res**2).sum(2)
    old=loss.argmin(1)
    # Joint search: each old rule plus one learned correction.
    coef=np.einsum('nbi,gij->nbgj',res,P)
    score=loss[:,:,None]-np.einsum('nbgj,gjk,nbgk->nbg',coef,A@A.transpose(0,2,1),coef)
    b,g=np.unravel_index(score.reshape(n,-1).argmin(1),score.shape[1:])
    c=coef[rows,b,g]
    def proposal(z):return base(z)[b]+np.einsum('ni,nij->nj',c,features(z)[g])
    val=obs(v)
    gain=(val-base(v)[old])**2-(val-proposal(v))**2
    accept=gain.mean(1)>1.645*gain.std(1,ddof=1)/np.sqrt(len(v))
    values=[accept,old,b,g,c[:,0],c[:,1]]
    for z in [test,far]:
        before=base(z)[old];after=proposal(z)
        for pred in [before,after,np.where(accept[:,None],after,before)]:
            values.append(np.sqrt(((pred-truth(z))**2).mean(1)))
    val4=(val+obs(v)+obs(v)+obs(v))/4
    gain=(val4-base(v)[old])**2-(val4-proposal(v))**2
    ok=gain.mean(1)>1.645*gain.std(1,ddof=1)/np.sqrt(len(v))
    values.extend([ok,np.where(ok,values[7],values[6]),np.where(ok,values[10],values[9])])
    return np.stack(values,1)
out=dict(grid=grid,rules=rules,columns='accept old new_base feature c0 c1 near_old near_always near_gate far_old far_always far_gate accept4 near_gate4 far_gate4'.split(),results={})
for k in ['normal','noise','hinge','wave','weak','both']:
    a=np.vstack([run(k,21600+i) for i in range(5)])
    print(k,np.round(a.mean(0)[[0,6,7,8,9,10,11,12,13,14]],4),np.mean(a[:,11]>a[:,9]+1e-8))
    out['results'][k]=dict(mean=a.mean(0).tolist(),raw=a.tolist())
json.dump(out,open('native_cognition_216_results.json','w'))
