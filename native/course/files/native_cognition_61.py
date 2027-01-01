"""第61课。OPENBLAS_NUM_THREADS=1 python native_cognition_61.py。沿用58课网络。"""
import numpy as np
A=np.arange(1,10)/10
def init(r):
    return [r.normal(0,.35,(5,24)),np.zeros(24),r.normal(0,.1,(24,9)),np.zeros(9)]
def episode(p,r,h,cue,policy):
    lo=np.zeros_like(h)
    hi=lo+1
    cache=[]
    for i in range(3):
        X=np.column_stack([cue,lo,hi,hi-lo,lo*0+i/2])
        z=np.tanh(X@p[0]+p[1])
        logits=z@p[2]+p[3]
        if policy=='train':
            prob=np.exp(logits-logits.max(1,keepdims=True))
            prob/=prob.sum(1,keepdims=True)
            idx=(prob.cumsum(1)<r.random((len(h),1))).sum(1).clip(0,8)
            cache.append((X,z,np.eye(9)[idx]-prob))
            a=A[idx]
        elif policy=='random': a=r.choice(A,len(h))
        elif policy=='bisect': a=.5
        else: a=A[logits.argmax(1)]
        q=lo+a*(hi-lo)
        # 环境只返回 q>h 的真假。区间维护与最终中点估计由人工指定。
        bit=q>h
        hi=np.where(bit,q,hi)
        lo=np.where(bit,lo,q)
    return abs(h-(lo+hi)/2),cache

def train(seed):
    r=np.random.default_rng(seed)
    p=init(r)
    m=[0]*4
    v=[0]*4
    for step in range(1,1201):
        cue=r.choice([-1.,1.],512)
        u=r.beta(1,r.choice([4,6,8],512))
        h=np.where(cue<0,u,1-u)
        err,cache=episode(p,r,h,cue,'train')
        adv=(err.mean()-err)/len(err)
        g=[0]*4
        for X,z,d in cache:
            d=d*adv[:,None]
            dz=(d@p[2].T)*(1-z*z)
            for j,b in enumerate([X.T@dz,dz.sum(0),z.T@d,d.sum(0)]):
                g[j]=g[j]+b
        for j in range(4):
            m[j]=.9*m[j]+.1*g[j]
            v[j]=.999*v[j]+.001*g[j]**2
            p[j]+=.006*m[j]/(1-.9**step)/(np.sqrt(v[j]/(1-.999**step))+1e-8)
    return p

def probe(p,h,cue,m):
    use=np.where(m==1,-cue,cue)
    lo=np.zeros_like(h)
    hi=lo+1
    for i in range(3):
        X=np.column_stack([use,lo,hi,hi-lo,lo*0+i/2])
        a=A[(np.tanh(X@p[0]+p[1])@p[2]+p[3]).argmax(1)]
        q=lo+np.where(m==2,.5,a)*(hi-lo)
        bit=q>h
        hi=np.where(bit,q,hi)
        lo=np.where(bit,lo,q)
    l=np.where(cue<0,lo,1-hi)
    b=np.where(cue<0,hi,1-lo)
    return abs(h-(lo+hi)/2),l,b

def world(r,s,k):
    c=r.choice([-1.,1.],len(s))
    u=r.beta(1,k,len(s))
    return np.where(s==2,r.random(len(s)),np.where(c*(1-2*s)<0,u,1-u)),c

def update(x,l,b):
    return np.column_stack([l-.5,b-.5,x[:,:-2]])

def fit(p,seed):
    # 仅训练模拟器可对同一任务重放三个策略，目标为各自的真实误差。
    r=np.random.default_rng(580+seed)
    n=256
    w=[r.normal(0,.24,(16,32)),np.zeros(32),r.normal(0,.1,(32,3)),np.zeros(3)]
    a=[0]*4
    v=[0]*4
    x=np.zeros((n,16))
    s=r.integers(3,size=n)
    for t in range(1,1501):
        s=np.where(r.random(n)<.06,r.integers(3,size=n),s)
        h,c=world(r,s,5)
        out=[probe(p,h,c,j) for j in range(3)]
        y=np.array([o[0] for o in out]).T*20
        z=np.tanh(x@w[0]+w[1])
        d=(z@w[2]+w[3]-y)/n
        dz=(d@w[2].T)*(1-z*z)
        for j,g in enumerate([x.T@dz,dz.sum(0),z.T@d,d.sum(0)]):
            a[j]=.9*a[j]+.1*g
            v[j]=.999*v[j]+.001*g*g
            w[j]-=.004*a[j]/(1-.9**t)/(np.sqrt(v[j]/(1-.999**t))+1e-8)
        idx=r.integers(3,size=n)
        x=update(x,*[np.choose(idx,[o[j] for o in out]) for j in (1,2)])
    return w

def choose(w,x):
    return (np.tanh(x@w[0]+w[1])@w[2]+w[3]).argmin(1)

def run(p,w,seed,noisy):
    r=np.random.default_rng(6100+seed)
    n=500
    ids=np.arange(n)
    ends=r.integers(32,49,(n,4)).cumsum(1)
    base=r.integers(2,size=n)
    recent=np.zeros((n,16))
    plain=recent.copy()
    banks=np.zeros((n,8,16))
    centers=np.full((n,8),np.inf)
    cur=np.zeros(n,dtype=int)
    paths=[]
    for t in range(208):
        phase=(t>=ends).sum(1)
        s=np.where(phase==3,2,base^(phase==1))
        if noisy and t==15: s=1-s
        h,c=world(r,s,5)
        # 以下选择器没有环境标记或切换时间。按最近6次对齐提示后的区间中点均值匹配。
        if t>=6:
            mu=recent[:,:12].mean(1)
            dist=abs(centers-mu[:,None])
            near=dist.argmin(1)
            new=(dist.min(1)>.23)&np.isinf(centers).any(1)
            cur=np.where(new,np.isinf(centers).argmax(1),near)
            old=centers[ids,cur]
            centers[ids,cur]=np.where(new,mu,.96*old+.04*mu)
        e,l,b=probe(p,h,c,choose(w,banks[ids,cur]))
        banks[ids,cur]=update(banks[ids,cur],l,b)
        recent=update(recent,l,b)
        f,l,b=probe(p,h,c,choose(w,plain))
        plain=update(plain,l,b)
        g=probe(p,h,c,2)[0]
        paths.append(np.stack([cur,e,f,g],1))
    z=np.array(paths).transpose(1,0,2)
    def at(t): return z[ids,t]
    a=at(ends[:,0]-1)[:,0]
    b=at(ends[:,1]-1)[:,0]
    back=at(ends[:,2]-1)[:,0]
    u=at(ends[:,3]-1)[:,0]
    switch=np.array([at(ends[:,0]+i)[:,0]!=a for i in range(11)])
    ret=np.array([at(ends[:,1]+i) for i in range(16)])
    out=[(z[:,16:22,0]!=z[:,15:16,0]).any(1).mean(),
         switch[1:].any(0).mean(),(a!=b).mean(),((a!=b)&(back==a)).mean(),
         ((u!=a)&(u!=b)).mean(),np.isfinite(centers).sum(1).mean()]
    for vals in [ret[0],ret[:6],ret[8:16],z[ids[:,None],(ends[:,3,None]+np.arange(16))]]:
        out.extend(vals[...,1:].reshape(-1,3).mean(0))
    return out

if __name__=='__main__':
    trials=[]
    for seed in range(3):
        p=train(seed)
        w=fit(p,seed)
        trials.append([run(p,w,seed,x) for x in (False,True)])
    print('3 seeds x 500 paired streams; A B A uniform A; first four lengths random 32..48')
    print('slot change within 6 after task16, within 10 after A->B, distinct A/B, distinct+return A, uniform distinct from A/B, mean slots at 208')
    print('then MAE triples: routed, fixed8, bisect; first return task, first6, tasks9-16, first16 after uniform')
    for label,d in zip(['clean','one anomalous task at 16'],np.array(trials).transpose(1,0,2)):
        print(label,'seeds',d.round(6),'mean',d.mean(0).round(6))
