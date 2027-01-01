"""第75课。OPENBLAS_NUM_THREADS=1 python native_cognition_75.py。仅需NumPy。"""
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
    return W
names=['blank','nearest','verify','learn-read','learn-read-write','split-verify']
def feats(dist,other,old,total,k):
    match=(total*old).mean(1)
    return np.column_stack([np.ones(len(old)),dist/5,(other-dist)/5,abs(old).mean(1),
                            match,abs(match),np.broadcast_to(k,(len(old),))/8])
def sigmoid(x):return 1/(1+np.exp(-np.clip(x,-30,30)))
def fit(seed):
    # 模拟器只在训练时标注候选规律是否一致；每个样本含0至8次核验。
    r=np.random.default_rng(7500+seed)
    n=50000
    gap=r.integers(1,13,n)
    old=r.choice([-1.,1.],(n,2,3))
    old[:,1]=-old[:,0]
    keys=np.zeros((n,2,16),int)
    keys[:,1]=np.arange(16)<gap[:,None]
    d=((keys^ (r.random(keys.shape)<.1)) != (r.random((n,1,16))<.1)).sum(2)
    idx=d.argmin(1)
    truth=old[:,0]*np.where(r.random((n,1))<.25,-1,1)
    chosen=old[np.arange(n),idx]
    target=(chosen==truth).all(1)
    def noisy():return np.where(r.random((n,8,3))<[.06,.12,.18],-1.,1.)
    k=r.integers(9,size=n)
    x=feats(d.min(1),d.max(1),chosen*noisy().mean(1),
            truth*(noisy()*(np.arange(8)<k[:,None])[:,:,None]).sum(1),k)
    w=np.zeros(x.shape[1])
    for _ in range(18):
        p=sigmoid(x@w)
        w-=np.linalg.solve((x.T*(p*(1-p)))@x+np.eye(len(w)),x.T@(p-target)+w)
    return w

def run(W,w,seed,gap,noise,stale):
    r=np.random.default_rng(7600+seed)
    n=800
    A=r.choice([-1.,1.],(n,3))
    K=r.integers(2,size=(n,16))
    B=K^(r.random((n,16)).argsort(1)<gap)
    _,y,_,slots=sample(7700+seed,n,160,.2)
    sensors=y[:-1,:,None]*np.where(r.random((160,n,3))<[.06,.12,.18],-1.,1.)
    # 五组共享输入、每组每条序列两个槽；每槽16位线索、3个关联值、时间戳
    M=len(names)
    N=M*n
    ids=np.arange(N)
    keys=np.zeros((N,2,16),int)
    bank=np.zeros((N,2,3))
    age=np.full((N,2),-1)
    a,b,c,d,_=W
    paths=[]
    new=-A if stale else A
    for block,(key,sign) in enumerate([(K,A),(B,-A),(K,new),(B,-A),(K,new)]):
        cue=np.tile(key^(r.random(key.shape)<noise),(M,1))
        dist=np.where(age>=0,(keys!=cue[:,None]).sum(2),17)
        index=(dist+np.tile(r.random((n,2)),(M,1))*.01).argmin(1)
        near=dist.min(1)
        old=bank[ids,index]
        valid=(near<=5)[:,None]
        h=np.zeros((N,D))
        total=np.zeros_like(old)
        k=np.zeros(N)
        fb=np.zeros(n)
        free=np.ones(n,bool)
        errors=[]
        def confidence():
            return sigmoid(feats(near,dist.max(1),old,total,k)@w)[:,None]*valid
        for i in range(32):
            j=i%4
            if j==0:free[:]=True
            t=block*32+i
            obs=sensors[t]*sign
            alpha=confidence()
            alpha[:n]=0
            alpha[n:2*n]=valid[n:2*n]
            alpha[2*n:3*n]=(valid & ((total*old).sum(1,keepdims=True)>=0))[2*n:3*n]
            alpha[5*n:]=(valid & ((total*old).sum(1,keepdims=True)>=0))[5*n:]
            # 旧知识折算为4条核验；候选不适用时只使用本段已到达的反馈。
            m=(total+4*alpha*old)/np.maximum(k[:,None]+4*alpha,1)
            u=np.tile(np.column_stack([obs,fb,free,np.full(n,j/3),abs(fb),np.full(n,j==0),np.ones(n)]),(M,1))
            u[:,:3]*=.35+m
            h=np.tanh(u@a+h@b)
            errors.append((np.sign(h@c[:,0]+d[0]).reshape(M,n)!=y[t]).mean(1))
            ask=slots[t//4]==j
            fb=ask*y[t]
            free[ask]=False
            total+=np.tile(obs*fb[:,None],(M,1))
            k+=np.tile(ask,M)
        # 普通方案匹配则覆盖，否则替换最久未用。最后一组以置信度决定合并或新建。
        assert (k==8).all()
        conf=confidence().ravel()
        learned=(ids>=4*n)&(ids<5*n)
        merge=learned & (conf>.8)
        replace=((ids>=5*n)&(near>0)) | ~valid.ravel() | (learned & ~merge & (near>0))
        slot=np.where(replace,age.argmin(1),index)
        bank[ids,slot]=np.where(merge[:,None],(total+4*old)/12,total/8)
        keys[ids,slot]=cue
        age[ids,slot]=block
        paths.append(np.array(errors))
    return np.stack([paths[1][:8].mean(0),paths[2][0],paths[2][:8].mean(0),
                     paths[2][8:].mean(0),paths[3][:8].mean(0),paths[4][:8].mean(0)],1)*100
if __name__=='__main__':
    from multiprocessing import Pool
    with Pool(3) as pool: models=pool.map(trial,[(s,2) for s in range(3)])
    gates=[fit(s) for s in range(3)]
    print('3 seeds x 800 paired streams per condition. Error %: first B 1-8, return A step1, return A 1-8, return A 9-32, second B 1-8, last A 1-8')
    for gap,noise in [(8,0),(8,.12),(2,.12)]:
        for stale in [False,True]:
            results=np.array([run(models[s],gates[s],s,gap,noise,stale) for s in range(3)])
            print('gap noise stale',gap,noise,stale)
            for name,row in zip(names,results.mean(0)): print(name,row.round(3))
            print('by seed first return 1-8',results[:,:,2].round(3))
