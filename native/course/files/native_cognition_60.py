"""第60课。OPENBLAS_NUM_THREADS=1 python native_cognition_60.py。复用第59课训练流程。"""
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

names=['none','fixed8','decay','learned','adaptive']
def read(x,w,kind):
    if kind==0: return x*0,None
    if kind==1: return x,None
    if kind==2: return x*np.repeat(.7**np.arange(8),2),None
    # 每个位置的可训练门。动态版额外使用该条记录和最新记录的中点差距。
    delta=np.zeros((1,8))
    if kind==4:
        m=(x[:,::2]+x[:,1::2])/2
        delta=np.abs(m-m[:,:1])
    gate=1/(1+np.exp(-w[4][0]-w[4][1]*delta))
    return x*np.repeat(gate,2,axis=1),(gate,delta)

def forward(x,w,k):
    u,aux=read(x,w,k)
    z=np.tanh(u@w[0]+w[1])
    return z@w[2]+w[3],z,u,aux

def fit(p,seed):
    r=np.random.default_rng(580+seed)
    n=256
    base=[r.normal(0,.24,(16,32)),np.zeros(32),r.normal(0,.1,(32,3)),np.zeros(3),np.zeros((2,8))]
    models=[[v.copy() for v in base] for _ in names]
    a=[[0]*5 for _ in names]
    v=[[0]*5 for _ in names]
    x=np.zeros((n,16))
    s=r.integers(3,size=n)
    for t in range(1,1501):
        s=np.where(r.random(n)<.06,r.integers(3,size=n),s)
        h,c=world(r,s,5)
        out=[probe(p,h,c,j) for j in range(3)]
        y=np.array([o[0] for o in out]).T*20
        for k,w in enumerate(models):
            pred,z,u,aux=forward(x,w,k)
            d=(pred-y)/n
            dz=(d@w[2].T)*(1-z*z)
            grads=[u.T@dz,dz.sum(0),z.T@d,d.sum(0)]
            if aux is not None:
                gate,delta=aux
                dg=((dz@w[0].T)*x).reshape(n,8,2).sum(2)*gate*(1-gate)
                grads.append(np.stack([dg.sum(0),(dg*delta).sum(0)]))
            for j,g in enumerate(grads):
                a[k][j]=.9*a[k][j]+.1*g
                v[k][j]=.999*v[k][j]+.001*g*g
                w[j]-=.004*a[k][j]/(1-.9**t)/(np.sqrt(v[k][j]/(1-.999**t))+1e-8)
        idx=r.integers(3,size=n)
        x=update(x,*[np.choose(idx,[o[j] for o in out]) for j in (1,2)])
    return models

# 所有方法共享第59课的固定窗口选择器。4条记录版本在输入尾部补零。
labels=['global8','split2x4','split2x8','clear_on_switch','bisect']
def experiment(p,w,seed,condition):
    rng=np.random.default_rng(60000+seed)
    n=1000
    ids=np.arange(n)
    polarity=rng.integers(2,size=n)
    banks=[np.zeros((n,slots,2*depth)) for slots,depth in [(1,8),(2,4),(2,8),(1,8)]]
    rows=[]
    for block,env in enumerate([0,1,0,1]):
        for t in range(40):
            # 真环境和可见标记分离，随机数调用在所有对照中一致。
            h,c=world(rng,polarity^env,5)
            noise=rng.integers(2,size=n)
            tag=np.full(n,env)
            if block>=2:
                if condition=='swapped': tag=1-tag
                if condition=='random': tag=noise
            if block or t:
                banks[3][tag!=prev]=0
            prev=tag.copy()
            scores=[]
            for i,bank in enumerate(banks):
                slot=tag if bank.shape[1]==2 else np.zeros(n,dtype=int)
                x=bank[ids,slot]
                inp=np.pad(x,((0,0),(0,16-x.shape[1])))
                action=forward(inp,w,1)[0].argmin(1)
                err,l,b=probe(p,h,c,action)
                bank[ids,slot]=update(x,l,b)
                scores.append(err.mean())
            scores.append(probe(p,h,c,2)[0].mean())
            rows.append(scores)
    return np.array(rows).reshape(4,40,5)

if __name__=='__main__':
    runs=[]
    conditions=['stable','swapped','random']
    for seed in range(3):
        p=train(seed)
        w=fit(p,seed)[1]
        runs.append([experiment(p,w,seed,c) for c in conditions])
    data=np.array(runs)
    for j in [0,4]:
        assert np.allclose(data[...,j],data[:,0:1,...,j])
    assert np.allclose(data[:,:,:2],data[:,0:1,:2])
    print('MAE',labels,'3 seeds x 1000 streams x A40 B40 A40 B40; paired tasks')
    np.set_printoptions(precision=7)
    for name,d in zip(conditions,data.transpose(1,0,2,3,4)):
        m=d.mean(0)
        print(name,'first A return by seed',d[:,2,0])
        print('first A return',m[2,0])
        print('first B return',m[3,0])
        print('both returns first 5',m[2:,:5].mean((0,1)))
        print('both returns last 10',m[2:,-10:].mean((0,1)))
        print('both returns overall',m[2:].mean((0,1)))
