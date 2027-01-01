"""Run OPENBLAS_NUM_THREADS=1 python3 native_cognition_186.py. No Torch needed."""
import numpy as np,json,time,resource
T=4;cost=.06
def data(r,n,k=16,case='iid'):
    # 12 stable factors and 12 nuisance factors mixed by a fixed sensor.
    R=np.linalg.qr(np.random.default_rng(99).normal(size=(24,24)))[0]
    h=r.normal(size=(n,k,12));i=r.integers(k,size=n);j=np.arange(n)
    def sense(a):
        return np.concatenate([a,r.normal(size=a.shape)*1.5],-1)@R
    x=sense(h+.15*r.normal(size=h.shape))
    noise=r.normal(size=(T,n,12))
    if case=='shared':noise[:]=noise[0]
    q=sense(h[j,i]+noise*(.95 if case!='hard' else 1.6))
    if case=='duplicate':q[:]=q[0]
    v=r.choice([-1.,1.],(n,k,8))
    return x,q,v,v[j,i],i
def model(P,batch,mode='sum',train=False):
    W,b=P;x,q,v,target,idx=batch
    n,k,_=x.shape;j=np.arange(n)
    diff=q[:,:,None,:]-x[None,:,:,:]
    d=diff@W
    s=-np.sum(d*d,axis=-1)
    if mode=='sum':s=s.cumsum(0)
    p=np.exp(s-s.max(2,keepdims=True));p/=p.sum(2,keepdims=True)
    pred=np.einsum('tnk,nkv->tnv',p,v)
    conf=(p*p).sum(2)
    f=np.stack([np.ones_like(conf),conf,(pred*pred).mean(2),np.broadcast_to(np.arange(T)[:,None]/3,conf.shape)],2)
    gate=1/(1+np.exp(-(f@b)));gate[-1]=1
    loss=((pred-target)**2).mean(2)/2
    future=np.zeros(n);adv=np.zeros_like(gate)
    for t in reversed(range(T)):
        adv[t]=loss[t]-cost-future
        future=gate[t]*loss[t]+(1-gate[t])*(cost+future)
    if not train:return p,gate
    # Differentiable expected stop cost plus supervision at each horizon.
    reach=np.vstack([np.ones(n),(1-gate[:-1]).cumprod(0)])
    dl=(reach*gate+.15)/n
    dg=reach*adv*gate*(1-gate)/n
    db=(dg[:,:,None]*f).sum((0,1))
    dy=(dl[:,:,None]*(pred-target)+2*b[2]*dg[:,:,None]*pred)/8
    dp=np.einsum('tnv,nkv->tnk',dy,v)+2*b[1]*dg[:,:,None]*p
    ds=p*(dp-(p*dp).sum(2,keepdims=True))
    if mode=='sum':ds=ds[::-1].cumsum(0)[::-1]
    dw=diff.reshape(-1,24).T@(-2*ds[:,:,:,None]*d).reshape(-1,12)
    return future.mean()+.15*loss.sum()/n,[dw,db]
def fit(seed,mode):
    r=np.random.default_rng(seed)
    P=[r.normal(0,.04,(24,12)),np.array([-2.,2.,2.,0.])]
    m=[0,0];u=[0,0]
    for t in range(1,351):
        batch=data(r,64)
        loss,grads=model(P,batch,mode,True)
        if t==1:
            for a,grad in zip(P,grads):
                orig=a.flat[0];a.flat[0]=orig+1e-6;hi=model(P,batch,mode,True)[0]
                a.flat[0]=orig-1e-6;lo=model(P,batch,mode,True)[0];a.flat[0]=orig
                assert abs((hi-lo)/2e-6-grad.flat[0])<1e-6
        for z,(a,g) in enumerate(zip(P,grads)):
            m[z]=.9*m[z]+.1*g;u[z]=.999*u[z]+.001*g*g
            a-=(.004 if z==0 else .025)*m[z]/(1-.9**t)/(np.sqrt(u[z]/(1-.999**t))+1e-8)
    return P
def run(seed):
    P=fit(seed,'sum');L=fit(seed,'last')
    if seed==0:np.savez('native_cognition_186_seed0.npz',W=P[0],b=P[1],lastW=L[0],lastb=L[1])
    r=np.random.default_rng(500+seed);out={}
    for case in ['iid','hard','shared','duplicate','more']:
        rows={}
        for _ in range(8):
            batch=data(r,128,32 if case=='more' else 16,case)
            x,q,v,y,i=batch;j=np.arange(len(i))
            p,g=model(P,batch);pl,gl=model(L,batch,'last')
            raw=-((q[:,:,None,:]-x)**2).sum(3).cumsum(0)
            # Deployment decisions depend only on prefixes. Full paths for paired evaluation.
            if _==0:
                alt=(x,q,v,-y,(i+1)%16)
                assert all(np.array_equal(a,b) for a,b in zip((p,g),model(P,alt)))
                q2=q.copy();q2[1:]=0
                assert np.allclose(model(P,(x,q2,v,y,i))[1][0],g[0])
            for name,score,t in [('raw4',raw,3),('last',pl,(gl>=.5).argmax(0)),('one',p,0),('two',p,1),('four',p,3),('adaptive',p,(g>=.5).argmax(0)),('matched',p,np.random.default_rng(seed*100+_).permutation((g>=.5).argmax(0)))]:
                pick=score[t,j].argmax(1);first=score[0].argmax(1)==i;ok=pick==i
                exact=(v[j,pick]==y).all(1)
                rows.setdefault(name,[]).append([ok.mean(),exact.mean(),np.mean(t),np.mean(ok-cost*t),np.mean(~first&ok),np.mean(first&~ok)])
        out[case]={k:np.mean(z,0).tolist() for k,z in rows.items()}
    return out
start=time.perf_counter()
raw=[run(i) for i in range(5)]
avg={c:{m:np.mean([r[c][m] for r in raw],0).tolist() for m in raw[0][c]} for c in raw[0]}
for c,v in avg.items():print(c,np.round(list(v.values()),4),flush=True)
with open('native_cognition_186_results.json','w') as f:json.dump(dict(columns=['slot','exact_value','extra_views','slot_utility','corrected_all','spoiled_all'],mean=avg,raw=raw,seconds=time.perf_counter()-start,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),f,indent=2)
