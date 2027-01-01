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
    n=48
    t=r.uniform(7,8.5,(n,1));w=r.uniform(1,2.8,(n,1));p=r.uniform(0,6.28,(n,1))
    stage=(np.arange(260)[None,:,None]>=r.integers(35,56,(n,5)).cumsum(1)[:,None,:]).sum(2)
    if mixed:
        perm=r.random((n,6)).argsort(1)
        stage=np.where(r.random((n,1))<.5,stage,np.take_along_axis(perm,stage,axis=1))
    a,b=np.array([(0,0),(1,0),(0,1),(1,1),(0,0),(1,-1)])[stage].T.reshape(2,260,n).transpose(0,2,1)
    x=r.uniform(1,11,(n,260))
    y=a*2*np.maximum(x-t,0)+b*1.25*np.sin(w*x+p)+r.normal(size=x.shape)
    return x.reshape(n,65,4).transpose(1,0,2).astype('f'),y.reshape(n,65,4).transpose(1,0,2).astype('f')
def net(x,y,P,mode,train=False,blind=False,adaptive=False):
    W,V,L,B=P
    u=(x-6)/5
    r=y-(L[0]*u+L[1])
    if blind:r=r*0
    if mode=='raw':f=np.stack([u,np.ones_like(u)],-1)
    else:
        a=u[...,None]*B[0]+B[1]
        f=(np.sin(a) if mode=='multi' else np.tanh(a))*.4
    z=np.concatenate([(f*r[...,None]).sum(2)/3,f.sum(2)/2,np.ones((*x.shape[:2],1),'f')],-1)
    h=np.zeros((x.shape[1],32),'f');cache=[];out=[]
    for inp,q in zip(z,f):
        v=h@V
        out.append((v[:,None,:]*q).sum(2))
        s=np.concatenate([h,inp],1)
        a1,a2=np.split(s@W,2,1)
        c=np.tanh(a1);g=1/(1+np.exp(-a2))
        cache.append((s,h,c,g,v))
        h=h+g*(c-h)
        if adaptive:
            assert not train
            ix=len(out)-1
            mask=np.mean((out[-1]-r[ix])**2,axis=1)>4
            if mask.any():
                b1,b2=np.split(np.concatenate([h[mask],inp[mask]],1)@W,2,1)
                h[mask]+=(np.tanh(b1)-h[mask])/(1+np.exp(-b2))
    pred=np.array(out)+L[0]*u+L[1]
    if not train:return pred
    e=(pred-y)/y.size
    dW=np.zeros_like(W);dV=np.zeros_like(V);dh=np.zeros_like(h)
    dz=np.empty_like(z)
    for i in reversed(range(len(cache))):
        s,h,c,g,v=cache[i]
        dv=(e[i,...,None]*f[i]).sum(1)
        dV+=h.T@dv
        da=np.concatenate([dh*g*(1-c*c),dh*(c-h)*g*(1-g)],1)
        dW+=s.T@da
        ds=da@W.T
        dz[i]=ds[:,32:]
        dh=dh*(1-g)+ds[:,:32]+dv@V.T
    k=f.shape[-1]
    dr=dz[:,:,:k]/3
    dl=e-(dr[:,:,None,:]*f).sum(-1)
    dB=np.zeros_like(B)
    if mode!='raw':
        df=e[...,None]*np.array([b[-1] for b in cache])[:,:,None,:]+dr[:,:,None,:]*r[...,None]+dz[:,:,None,k:2*k]/2
        d=df*.4*(np.cos(a) if mode=='multi' else 1-(f/.4)**2)
        dB=np.stack([(d*u[...,None]).sum((0,1,2)),d.sum((0,1,2))])
    return [dW,dV,np.array([(dl*u).sum(),dl.sum()]),dB]
def init(mode,seed):
    r=np.random.default_rng(22000+seed);k=2 if mode=='raw' else 12
    B=r.normal(size=(2,k))
    if mode=='multi':B[0]=np.linspace(.3,14,k)
    return [np.asarray(p,dtype='f') for p in [r.normal(0,.12,(33+2*k,64)),r.normal(0,.12,(32,k)),r.normal(size=2),B]]
def train(job):
    mode,seed=job;P=init(mode,seed)
    r=np.random.default_rng(220000+seed)
    m=[0]*4;v=[0]*4
    for i in range(1,1201):
        x,y=batch(r,True)
        for j,d in enumerate(net(x,y+x+2,P,mode,True)):
            m[j]=.9*m[j]+.1*d;v[j]=.999*v[j]+.001*d*d
            P[j]-=([.006,.006,.04,.01][j]*(1 if i<1000 else .3))*m[j]/(1-.9**i)/(np.sqrt(v[j]/(1-.999**i))+1e-8)
    print(mode,seed,P[2],flush=True)
    return P
jobs=[(mode,i) for mode in ['raw','tanh','multi'] for i in range(3)]
if __name__=='__main__':
    from multiprocessing import Pool
    with Pool(9) as pool:params=pool.map(train,jobs)
    np.savez('native_cognition_220_weights.npz',**{f'p{i}_{j}':a for i,P in enumerate(params) for j,a in enumerate(P)})
def check():
    r=np.random.default_rng(88)
    x=r.uniform(1,11,(6,4,4));y=r.normal(8,3,x.shape)
    for mode in ('tanh','multi'):
        P=[p.astype(float) for p in init(mode,0)]
        def loss():return .5*np.mean((net(x,y,P,mode)-y)**2)
        for p,d in zip(P,net(x,y,P,mode,True)):
            j=np.unravel_index(abs(d).argmax(),d.shape)
            h=1e-5;p[j]+=h;hi=loss();p[j]-=2*h;lo=loss();p[j]+=h
            assert abs((hi-lo)/(2*h)-d[j])<1e-5
        yy=y.copy();yy[3:]+=10
        assert np.allclose(net(x,yy,P,mode)[:4],net(x,y,P,mode)[:4])
def evaluate():
    check()
    A=np.load('native_cognition_220_weights.npz')
    data={}
    for shuffle,key in enumerate(['standard','shuffled']):
        streams=[run(31900+i,shuffle) for i in range(120)]
        def pad(j):return np.array([np.pad(s[j],(0,332-len(s[j]))) for s in streams],'f').reshape(120,83,4).transpose(1,0,2)
        x,y=pad(0),pad(1)
        groups={}
        for i,(mode,seed) in enumerate(jobs):
            P=[A[f'p{i}_{j}'] for j in range(4)]
            for blind,extra in [(False,False),(True,False),(False,True)]:
                pred=net(x,y,P,mode,blind=blind,adaptive=extra).transpose(1,0,2).reshape(120,332)
                scores=[float(np.mean((p[:len(t)]-t)**2)**.5) for p,(_,_,t) in zip(pred,streams)]
                groups.setdefault(mode+('_blind' if blind else '_extra' if extra else ''),[]).append(scores)
        if os.path.isfile('native_cognition_219_results.json'):
            with open('native_cognition_219_results.json') as f:groups['219mixed']=np.array(json.load(f)[key])[:,4:7,0].T.tolist()
        data[key]=groups
        for name,vals in groups.items():print(key,name,np.mean(vals),np.mean(vals,axis=1))
    json.dump(data,open('native_cognition_220_results.json','w'))
if __name__=='__main__':evaluate()
