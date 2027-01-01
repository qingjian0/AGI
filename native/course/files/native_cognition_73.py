"""第73课。OPENBLAS_NUM_THREADS=1 python native_cognition_73.py。仅需 NumPy。"""
import numpy as np
D=16
def init(seed):
    r=np.random.default_rng(seed)
    return [r.normal(0,.3,(9,D)),np.linalg.qr(r.normal(size=(D,D)))[0]*.85,
            r.normal(0,.16,(D,3)),np.zeros(3)]

def sample(seed,n,T,rate):
    r=np.random.default_rng(seed)
    def signs(p,size):return np.where(r.random(size)<p,-1.,1.)
    truth=signs(rate,(T+1,n))
    truth[0]=signs(.5,n)
    truth=truth.cumprod(0)
    # 隐藏来源可靠性偶尔翻转，三路传感器基础误差不同。
    trust=signs(.025,(T,n,3))
    trust[0]=signs(.15,(n,3))
    obs=truth[:-1,:,None]*trust.cumprod(0)*signs([.06,.12,.18],(T,n,3))
    return obs,truth,r.random((T,n)),r.integers(4,size=(T//4,n))

def inputs(data):
    obs,y,coins,slots=data
    T,n=obs.shape[:2]
    j=np.broadcast_to(np.arange(T)[:,None]%4,(T,n))
    schedule=slots.repeat(4,axis=0)
    fb=np.zeros((T,n))
    fb[1:]=((schedule==j)*y[:-1])[:-1]
    return np.concatenate([obs,np.stack([fb,j<=schedule,j/3,abs(fb),j==0,np.ones_like(fb)],2)],2),np.stack([y[:-1],y[1:]],2)

names=['fixed72','hebb','delta','write','forget','meta','joint']
def rule(m,z,q,v,k):
    # z=上一步核验值乘传感器读数，q=是否核验。各传感器共享门参数。
    if k==0:return (1-q)*.8*m+z,None
    if k==1:return np.clip(.8*m+.5*z,-1,1),None
    if k==2:return m+.65*(z-q*m),None
    # w 决定覆盖比例，f 决定遗忘后剩余比例
    w=1/(1+np.exp(-v[0]-v[1]*m*z-v[2]*m*m)) if k!=4 else 1.
    f=1/(1+np.exp(-v[3]-v[4]*m*m-v[5]*q)) if k!=3 else .8
    return (1-q*w)*f*m+w*z,(m,z,q,w,f)

def compute(W,x,y,k,train=False):
    a,b,c,d,v=W
    n=x.shape[1]
    h=np.zeros((n,D))
    m=np.zeros((n,3))
    cache=[]
    errors=[]
    loss=0.
    for t,u in enumerate(x):
        fb=u[:,3:4]
        m,aux=rule(m,x[t-1,:,:3]*fb,abs(fb),v,k)
        r=u.copy()
        if t: r[:,:3]*=.35+m
        prev=h
        h=np.tanh(r@a+prev@b)
        p=np.tanh(h@c[:,:2]+d[:2])
        if not train:
            errors.append((np.sign(p[:,0])!=y[t,:,0]).astype(float))
            continue
        e=p-y[t]
        loss+=.5*np.sum(e*e*[1,.5])
        cache.append((r,prev,h,e*(1-p*p)*[1,.5],aux))
    if not train:return np.array(errors)
    G=[np.zeros_like(i) for i in W]
    dh=dm=0.
    for t in reversed(range(len(cache))):
        r,prev,h,dz,aux=cache[t]
        G[2][:,:2]+=h.T@dz
        G[3][:2]+=dz.sum(0)
        dh=(dh+dz@c[:,:2].T)*(1-h*h)
        G[0]+=r.T@dh
        G[1]+=prev.T@dh
        if aux is not None:
            m0,z,q,w,f=aux
            if k==5:
                # 单独监督记忆预测当前来源的符号可靠性；测试期不读取标签。
                mt=(1-q*w)*f*m0+w*z
                dm=dm+(mt-x[t,:,:3]*y[t,:,:1])/3
            else:
                dm=dm+(dh@a[:3].T)*x[t,:,:3]
            dw=dm*(z-q*f*m0)*w*(1-w)
            df=dm*(1-q*w)*m0*f*(1-f)
            if k==3: df.fill(0)
            G[4]+=np.array([dw.sum(),(dw*m0*z).sum(),(dw*m0*m0).sum(),
                            df.sum(),(df*m0*m0).sum(),(df*q).sum()])
            dm=dm*(1-q*w)*f+dw*(v[1]*z+2*v[2]*m0)+df*2*v[4]*m0
        dh=dh@b.T
    return loss/(n*len(x)),[g/(n*len(x)) for g in G]

def check():
    W=init(0)+[np.arange(6)*.17]
    data=inputs(sample(234,16,12,.05))
    for k in [3,4,6]:
        _,g=compute(W,*data,k,True)
        for j in range(6):
            vals=[]
            for s in [-1,1]:
                V=W[:-1]+[W[-1].copy()]
                V[-1][j]+=s*1e-5
                vals.append(compute(V,*data,k,True)[0])
            assert abs((vals[1]-vals[0])/2e-5-g[-1][j])<1e-7

def trial(arg):
    seed,k=arg
    W=init(seed)+[np.array([1.,0.,0.,1.4,0.,0.])]
    a=[0]*5
    b=[0]*5
    for t in range(1,601):
        _,g=compute(W,*inputs(sample(700000+seed*1000+t,96,24,.05)),k,True)
        for i,d in enumerate(g):
            a[i]=.9*a[i]+.1*d
            b[i]=.999*b[i]+.001*d*d
            W[i]-=.006*a[i]/(1-.9**t)/(np.sqrt(b[i]/(1-.999**t))+1e-8)
    assert all(np.isfinite(z).all() for z in W)
    rates=[compute(W,*inputs(sample(79000+seed+10*i,500,96,rate)),k).mean()
           for i,rate in enumerate([.05,.2])]
    # 配对 ABA 与 CBA，B 和末段 A 完全相同。A、C 独立采样，B 与 A 方向相反。
    r=np.random.default_rng(73000+seed)
    n=2000
    _,y,coins,slots=sample(74500+seed,n,96,.2)
    A,C=r.choice([-1.,1.],(2,n,3))
    base=y[:-1,:,None]*np.where(r.random((96,n,3))<[.06,.12,.18],-1.,1.)
    def test(first):
        obs=base.copy()
        obs[:32]*=first
        obs[32:64]*=-A
        obs[64:]*=A
        return compute(W,*inputs((obs,y,coins,slots)),k)
    u=test(A)
    v=test(C)
    return np.array(rates+[u[32:40].mean(),u[64:72].mean(),v[64:72].mean(),u[80:].mean(),(v[64:72]-u[64:72]).mean()])*100,W[-1]

if __name__=='__main__':
    from multiprocessing import Pool
    check()
    print('Gate finite differences passed. 3 seeds x 600 updates x 96 streams x 24 steps.')
    print('Error %: normal, fast, first8 B, first8 returned A, matched CBA first8 A, last16 A, CBA minus ABA pp')
    with Pool(3) as pool:
        for k,label in enumerate(names):
            runs=pool.map(trial,[(s,k) for s in range(3)])
            d=np.array([row for row,w in runs])
            print(label,d.mean(0).round(4),'normal/fast seeds',d[:,:2].round(4),'mean gate parameters',np.mean([w for row,w in runs],0).round(3),flush=True)
