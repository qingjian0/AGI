"""第74课。OPENBLAS_NUM_THREADS=1 python native_cognition_74.py。仅需NumPy。"""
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

labels=['single','hash4','nearest','soft','fastslow','LRU2','replay','blank']
def compare(W,seed,gap,noise,stress):
    # 每段提供一次16位环境线索，模型不知道环境编号。所有方案共享分段与隐藏状态重置。
    n=600
    ids=np.arange(n)
    r=np.random.default_rng(7400+seed)
    A,C,Dsign=r.choice([-1.,1.],(3,n,3))
    key=r.integers(2,size=(4,n,16))
    key[1]=key[0]
    key[1,ids[:,None],r.random((n,16)).argsort(1)[:,:gap]]^=1
    corrupt=r.random((4,n,16))<noise
    _,y,_,slots=sample(7410+seed,n,128,.2)
    raw=y[:-1,:,None]*np.where(r.random((128,n,3))<[.06,.12,.18],-1.,1.)
    a,b,c,d,_=W
    tie=r.random((4,n,3))*.01
    def replay(control):
        archive=[]
        dyn=np.zeros((n,2,16),int)
        mem=np.zeros((n,2,3))
        age=np.full((n,2),-1)
        paths=[]
        for t in ([0,1,2,3] if stress else [0,1,3]):
            env=[2 if control else 0,1,3,0][t]
            cue=key[env]^corrupt[t]
            obs=raw[32*t:32*t+32]*[A,-A,C,Dsign][env]
            truth=y[32*t:32*t+32]
            audits=slots[t*8:t*8+8]+np.arange(8)[:,None]*4
            initm=np.zeros((len(labels),n,3))
            if archive:
                keys,values,logs=[np.stack(k,axis=1) for k in zip(*archive)]
                dist=(keys!=cue[:,None]).sum(2)
                near=(dist+tie[t,:,:dist.shape[1]]).argmin(1)
                valid=(dist.min(1)<=5)[:,None]
                initm[0]=values[:,-1]
                match=(keys[:,:,:2]==cue[:,None,:2]).all(2)
                initm[1]=values[ids,match.shape[1]-1-match[:,::-1].argmax(1)]*match.any(1)[:,None]
                initm[2]=values[ids,near]*valid
                weights=np.exp(-dist.astype(float))
                initm[3]=(weights[:,:,None]*values).sum(1)/(weights.sum(1,keepdims=True)+np.exp(-5.))
                initm[4]=logs[ids,near].mean(1)*valid
                # replay with smaller learning rate, two passes over 8 verified associations
                for _ in range(2):
                    for z in logs[ids,near].transpose(1,0,2):
                        initm[6]+=.2*(z-initm[6])
                initm[6]*=valid
            dd=np.where(age>=0,(dyn!=cue[:,None]).sum(2),99)
            found=dd.min(1)<=5
            slot=np.where(found,(dd+tie[t,:,:2]).argmin(1),age.argmin(1))
            initm[5]=mem[ids,slot]*found[:,None]
            h=np.zeros((len(labels),n,D))
            m=initm.copy()
            errors=[]
            fb=np.zeros(n)
            free=np.ones(n,bool)
            # 存档统一用本段核验值独立重建，防止写回污染。
            record=np.zeros((n,3))
            for i in range(32):
                j=i%4
                if j==0: free[:]=True
                u=np.column_stack([obs[i],fb,free,np.full(n,j/3),abs(fb),np.full(n,j==0),np.ones(n)])
                X=np.broadcast_to(u,(len(labels),n,9)).copy()
                X[:,:,:3]*=.35+m
                h=np.tanh(X@a+h@b)
                errors.append(np.sign(h@c[:,0]+d[0])!=truth[i])
                ask=audits[i//4]==i
                free[ask]=False
                fb=truth[i]*ask
                z=obs[i]*fb[:,None]
                m+=.65*(z-ask[:,None]*m)
                record+=.65*(z-ask[:,None]*record)
            logs=obs[audits,ids]*truth[audits,ids,None]
            archive.append((cue,record,logs.transpose(1,0,2)))
            age[ids,slot]=t
            dyn[ids,slot]=cue
            mem[ids,slot]=record
            paths.append(np.array(errors))
        return paths
    u,v=replay(False),replay(True)
    def avg(x):return x.mean((0,2))*100
    return np.array([avg(u[1][:8]),avg(u[-1][:1]),avg(u[-1][:8]),avg(v[-1][:8]),avg(u[-1][-16:])]).T
if __name__=='__main__':
    from multiprocessing import Pool
    with Pool(3) as pool: models=pool.map(trial,[(s,2) for s in range(3)])
    print('3 seeds x 600 paired streams; error %. B first8, return first1, ABA first8, CBA first8, return last16, benefit pp. Stress adds D after B.')
    for setting in [(8,0,False),(8,.12,False),(2,.12,False),(8,0,True)]:
        print('gap, noise, stress',setting)
        out=np.array([compare(w,s,*setting) for s,w in enumerate(models)])
        for label,row in zip(labels,out.mean(0)):
            print(label,np.round(np.r_[row,row[3]-row[2]],3))
        print('per seed return first8',out[:,:,2].round(3))
