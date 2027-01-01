import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,json,itertools
def run(seed,shuffle=False):
    r=np.random.default_rng(seed)
    t=r.uniform(7,8.5);w=r.uniform(1,2.8);p=r.uniform(0,6.28)
    lengths=r.integers(35,56,6)
    stage=np.repeat(np.arange(6),lengths)
    if shuffle:stage=r.permutation(6)[stage]
    a,b=np.array([(0,0),(1,0),(0,1),(1,1),(0,0),(1,-1)])[stage].T
    x=r.uniform(1,11,len(stage))
    clean=a*2*np.maximum(x-t,0)+b*1.25*np.sin(w*x+p)
    y=clean+r.normal(size=len(x))
    return x,y+x+2,clean+x+2
def batch(r,mixed=False):
    n=24
    t=r.uniform(7,8.5,(n,1));w=r.uniform(1,2.8,(n,1));p=r.uniform(0,6.28,(n,1))
    stage=(np.arange(260)[None,:,None]>=r.integers(35,56,(n,5)).cumsum(1)[:,None,:]).sum(2)
    if mixed:
        perm=r.random((n,6)).argsort(1)
        stage=np.where(r.random((n,1))<.5,stage,np.take_along_axis(perm,stage,axis=1))
    a,b=np.array([(0,0),(1,0),(0,1),(1,1),(0,0),(1,-1)])[stage].T.reshape(2,260,n).transpose(0,2,1)
    x=r.uniform(1,11,(n,260))
    y=a*2*np.maximum(x-t,0)+b*1.25*np.sin(w*x+p)+r.normal(size=x.shape)
    return x.reshape(n,65,4).transpose(1,0,2).astype('f'),y.reshape(n,65,4).transpose(1,0,2).astype('f')
modes=['fixed_hand','fixed_tanh','learn_hand','learn_tanh','future','rebuild','smooth','joint','ols_init']
def init(seed,mode):
    r=np.random.default_rng(22100+seed)
    P=[r.normal(0,s,shape).astype('f') for s,shape in [(.12,(57,64)),(.12,(32,12)),(1,2),(1,(2,12))]]
    if mode.startswith('fixed'):P[2][:]=[5,8]
    return P
def net(x,y,P,mode,train=False,value=False):
    W,V,L,B=P
    u=(x-6)/5
    r=y-(L[0]*u+L[1])
    if mode.endswith('hand'):
        f=np.concatenate([np.maximum(x[...,None]-7.75,0)/3,np.exp(-1.5*(x[...,None]-np.arange(1,12,dtype='f'))**2)],-1)
    else:f=.4*np.tanh(u[...,None]*B[0]+B[1])
    z=np.concatenate([(f*r[...,None]).sum(2)/3,f.sum(2)/2,np.ones((*x.shape[:2],1),x.dtype)],-1)
    H=np.zeros((*x.shape[:2],32),x.dtype)
    cache=[]
    for i in range(len(x)-1):
        s=np.concatenate([H[i],z[i]],1)
        a=s@W;c=np.tanh(a[:,:32]);g=1/(1+np.exp(-a[:,32:]))
        H[i+1]=H[i]+g*(c-H[i])
        cache.append((s,c,g))
    v=H@V
    if not train:return (v[:,:,None,:]*f).sum(-1)+L[0]*u+L[1]
    dv=np.zeros_like(v);df=np.zeros_like(f);dr=np.zeros_like(r)
    loss=0.
    tasks=[(slice(None),slice(None),1.)]
    if mode in ('future','joint'):tasks.append((slice(None,-1),slice(1,None),.25))
    if mode in ('rebuild','joint'):tasks.append((slice(1,None),slice(None,-1),.25))
    for a,b,w in tasks:
        err=(v[a,:,None,:]*f[b]).sum(-1)-r[b]
        loss+=.5*w*np.mean(err**2)
        e=err*(w/err.size)
        dv[a]+=(e[...,None]*f[b]).sum(2)
        df[b]+=e[...,None]*v[a,:,None,:]
        dr[b]-=e
    dV=H.reshape(-1,32).T@dv.reshape(-1,12)
    dh=dv@V.T
    if mode in ('smooth','joint'):
        delta=H[1:]-H[:-1]
        loss+=.5*np.mean(delta**2)
        dh[1:]+=delta/delta.size;dh[:-1]-=delta/delta.size
    if value:return loss
    dW=np.zeros_like(W);dz=np.zeros_like(z)
    for i in reversed(range(len(cache))):
        s,c,g=cache[i];d=dh[i+1]
        da=np.concatenate([d*g*(1-c*c),d*(c-H[i])*g*(1-g)],1)
        dW+=s.T@da
        ds=da@W.T
        dh[i]+=d*(1-g)+ds[:,:32];dz[i]=ds[:,32:]
    q=dz[:,:,:12]/3
    dr+=(q[:,:,None,:]*f).sum(-1)
    dL=-np.array([(dr*u).sum(),dr.sum()]) if not mode.startswith('fixed') else np.zeros_like(L)
    dB=np.zeros_like(B)
    if not mode.endswith('hand'):
        df+=q[:,:,None,:]*r[...,None]+dz[:,:,None,12:24]/2
        d=df*.4*(1-(f/.4)**2)
        dB=np.stack([(d*u[...,None]).sum((0,1,2)),d.sum((0,1,2))])
    return [dW,dV,dL,dB]
def train(job):
    mode,seed=job;P=init(seed,mode)
    r=np.random.default_rng(221000+seed)
    m=[0]*4;v=[0]*4
    if mode=='ols_init':
        xx,yy=batch(np.random.default_rng(221000+seed),True)
        P[2][:]=np.linalg.lstsq(np.c_[((xx.ravel()-6)/5),np.ones(xx.size)],(yy+xx+2).ravel(),rcond=None)[0]
    for i in range(1,601):
        x,y=batch(r,True)
        for j,d in enumerate(net(x,y+x+2,P,mode,True)):
            m[j]=.9*m[j]+.1*d;v[j]=.999*v[j]+.001*d*d
            P[j]-=([.006,.006,.04,.01][j]*(1 if i<500 else .3))*m[j]/(1-.9**i)/(np.sqrt(v[j]/(1-.999**i))+1e-8)
    print(mode,seed,flush=True)
    return P
jobs=[(mode,i) for i in range(3) for mode in modes]
if __name__=='__main__':
    from multiprocessing import Pool
    with Pool(8) as pool:params=pool.map(train,jobs)
    np.savez('native_cognition_221_weights.npz',**{f'{mode}_{seed}_{j}':a for (mode,seed),P in zip(jobs,params) for j,a in enumerate(P)})
def check():
    r=np.random.default_rng(31)
    x=r.uniform(1,11,(7,4,4));y=r.normal(8,3,x.shape)
    errors=[]
    for mode in modes:
        P=[p.astype(float) for p in init(0,mode)]
        for p,d in zip(P,net(x,y,P,mode,True)):
            if not d.any():continue
            j=np.unravel_index(abs(d).argmax(),d.shape)
            h=1e-5;p[j]+=h;hi=net(x,y,P,mode,True,True)
            p[j]-=2*h;lo=net(x,y,P,mode,True,True);p[j]+=h
            errors.append(float(abs((hi-lo)/(2*h)-d[j])))
        yy=y.copy();yy[3:]+=10
        assert np.allclose(net(x,yy,P,mode)[:4],net(x,y,P,mode)[:4])
    assert max(errors)<1e-5
    return max(errors)
def evaluate():
    A=np.load('native_cognition_221_weights.npz')
    data={'max_gradient_check_error':check()}
    for start in (31900,42100):
        for shuffle in (False,True):
            streams=[run(start+i,shuffle) for i in range(120)]
            def pad(j):return np.array([np.pad(s[j],(0,332-len(s[j]))) for s in streams],'f').reshape(120,83,4).transpose(1,0,2)
            x,y=pad(0),pad(1)
            groups={}
            for mode,seed in jobs:
                P=[A[f'{mode}_{seed}_{j}'] for j in range(4)]
                pred=net(x,y,P,mode).transpose(1,0,2).reshape(120,332)
                scores=[float(np.mean((p[:len(t)]-t)**2)**.5) for p,(_,_,t) in zip(pred,streams)]
                groups.setdefault(mode,[]).append(scores)
            data[f'{start}_shuffle_{shuffle}']=groups
            print(start,shuffle)
            for name,vals in groups.items():print(name,round(np.mean(vals),4),np.round(np.mean(vals,axis=1),4))
    json.dump(data,open('native_cognition_221_results.json','w'))
if __name__=='__main__':evaluate()
