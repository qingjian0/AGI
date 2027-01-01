"""第72课。OPENBLAS_NUM_THREADS=1 python native_cognition_72.py。仅依赖NumPy。"""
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

def grad(w,x,y,K):
    T,n=x.shape[:2]
    h=np.zeros((n,D))
    G=[np.zeros_like(q) for q in w]
    # 非重叠分块。块间保留前向状态，切断反向梯度；整条序列结束才更新权重。
    for start in range(0,T,max(K,1)):
        block=[]
        for t in range(start,min(T,start+max(K,1))):
            prev=h
            h=np.tanh(x[t]@w[0]+prev@w[1])
            p=np.tanh(h@w[2][:,:2]+w[3][:2])
            dz=(p-y[t])*(1-p*p)*[1,.5]
            G[2][:,:2]+=h.T@dz
            G[3][:2]+=dz.sum(0)
            if K: block.append((t,prev,h,dz))
        dh=0
        for t,prev,state,dz in reversed(block):
            dh=(dh+dz@w[2][:,:2].T)*(1-state**2)
            G[0]+=x[t].T@dh
            G[1]+=prev.T@dh
            dh=dh@w[1].T
    return [g/(T*n) for g in G]

def evaluate(w,x,y):
    # 同一核验记录下，精确重放最近 L 个输入。每行代表一种历史长度。
    T,n=x.shape[:2]
    Ls=[1,2,4,8,16]
    H=np.zeros((16,n,D))
    full=np.zeros((n,D))
    errors=[]
    for t in range(T):
        u=x[t]@w[0]
        full=np.tanh(u+full@w[1])
        H[1:]=np.tanh(u+H[:-1]@w[1])
        H[0]=np.tanh(u)
        pred=np.sign(np.concatenate([H[np.array(Ls)-1],full[None]])@w[2][:,:2]+w[3][:2])
        errors.append((pred!=y[t]).mean(1))
    return np.mean(errors,0)*100

from time import process_time
methods=['full','local','hebb','aux','feedback','plastic','hybrid','frozen','plastic_full']
def transform(x):
    # 上次核验后的观测-真值关联。只读上一时刻的传感器；两次核验之间逐步衰减。
    out=x.copy()
    trace=np.zeros_like(x[0,:,:3])
    for t in range(1,len(x)):
        fb=x[t,:,3:4]
        trace=np.where(fb!=0,x[t-1,:,:3]*fb,.8*trace)
        out[t,:,:3]=x[t,:,:3]*(.35+trace)
    return out

def special(w,x,y,method,B):
    T,n=x.shape[:2]
    h=np.zeros((n,D))
    G=[np.zeros_like(q) for q in w]
    for t in range(T):
        prev=h
        h=np.tanh(x[t]@w[0]+prev@w[1])
        p=np.tanh(h@w[2][:,:2]+w[3][:2])
        dz=(p-y[t])*(1-p*p)*[1,.5]
        G[2][:,:2]+=h.T@dz
        G[3][:2]+=dz.sum(0)
        if method=='hebb':
            # Oja 局部关联规则，读出层仍有监督
            norm=(h*h).sum(0)
            G[0]+=w[0]*norm-x[t].T@h
            G[1]+=w[1]*norm-prev.T@h
        else:
            if method=='aux':
                # 独立局部预测头，预测下一时刻的三路传感器
                if t==T-1:continue
                q=np.tanh(h@w[4])
                err=(q-x[t+1,:,:3])*(1-q*q)
                G[4]+=h.T@err
                dh=err@w[4].T
            else: dh=dz@B
            dh*=1-h*h
            G[0]+=x[t].T@dh
            G[1]+=prev.T@dh
    return [g/(T*n) for g in G]

def plastic_eval(w,x,y):
    # 从每个起点独立重放，禁止窗口外核验泄漏
    ans=[]
    for L in [1,2,4,8,16]:
        pad=np.pad(x,((L-1,0),(0,0),(0,0)))
        seq=np.stack([pad[t:t+len(x)] for t in range(L)]).reshape(L,-1,9)
        h=np.zeros((seq.shape[1],D))
        for u in transform(seq):
            h=np.tanh(u@w[0]+h@w[1])
        pred=np.sign(h@w[2][:,:2]+w[3][:2])
        ans.append((pred!=y.reshape(-1,2)).mean(0)*100)
    return np.array(ans+[evaluate(w,transform(x),y)[-1]])

def trial(args):
    seed,method=args
    w=init(seed)
    rng=np.random.default_rng(7200+seed)
    B=rng.normal(0,.16,(2,D))
    if method=='aux':w.append(rng.normal(0,.16,(D,3)))
    a=[0]*len(w)
    b=[0]*len(w)
    start=process_time()
    for t in range(1,601):
        x,y=inputs(sample(700000+seed*1000+t,96,24,.05))
        if method in ('hebb','aux','feedback'):g=special(w,x,y,method,B)
        else:
            if method.startswith('plastic'):x=transform(x)
            k=24 if method in ('full','plastic_full') or (method=='hybrid' and t%8==0) else int(method!='frozen')
            g=grad(w,x,y,k)
        for i,d in enumerate(g):
            if method=='hebb' and i<2:
                w[i]-=.01*d
                continue
            a[i]=.9*a[i]+.1*d
            b[i]=.999*b[i]+.001*d*d
            w[i]-=.006*a[i]/(1-.9**t)/(np.sqrt(b[i]/(1-.999**t))+1e-8)
    sec=process_time()-start
    assert all(np.isfinite(v).all() for v in w)
    fn=plastic_eval if method.startswith('plastic') else evaluate
    return sec,[fn(w,*inputs(sample(79000+seed+10*i,500,96,rate))) for i,rate in enumerate([.05,.2])]

if __name__=='__main__':
    from multiprocessing import Pool
    print('3 seeds. 600 batches x 96 x 24. CPU process seconds median, excluding evaluation.')
    with Pool(3) as pool:
        for method in methods:
            runs=pool.map(trial,[(s,method) for s in range(3)])
            print(method,round(np.median([v[0] for v in runs]),3),flush=True)
            for i,d in enumerate(np.array([v[1] for v in runs]).transpose(1,0,2,3)):
                print([.05,.2][i],'history 1 2 4 8 16 full',d.mean(0)[:,0].round(3),
                      'next',round(d.mean(0)[-1,1],3),'seeds',d[:,-1,0].round(3),flush=True)
