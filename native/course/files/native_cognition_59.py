"""第59课。运行 OPENBLAS_NUM_THREADS=1 python native_cognition_59.py。沿用第58课任务。"""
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

def test(p,models,seed,beta):
    r=np.random.default_rng(58000+seed)
    n=1000
    xs=[np.zeros((n,16)) for _ in names]
    rows=[]
    for phase in [0,1,2,0]:
        for t in range(40):
            h,c=world(r,np.full(n,phase),beta)
            row=[]
            for k,w in enumerate(models):
                act=forward(xs[k],w,k)[0].argmin(1)
                err,l,b=probe(p,h,c,act)
                xs[k]=update(xs[k],l,b)
                row.append(err.mean())
            rows.append(row)
    return np.array(rows).reshape(4,40,5)

if __name__=='__main__':
    runs=[]
    for seed in range(3):
        p=train(seed)
        models=fit(p,seed)
        runs.append([test(p,models,seed,b) for b in (5,2)])
    print('MAE; 3 seeds, each 1000 streams x 160 tasks per condition',names)
    np.set_printoptions(precision=7)
    for beta,data in zip([5,2],np.array(runs).transpose(1,0,2,3,4)):
        print('Beta',beta,'seed means',data.mean((1,2)))
        m=data.mean(0)
        print('overall',m.mean((0,1)))
        print('phases valid/reverse/uniform/restore',m.mean(1))
        print('first 5 after reversal',m[1,:5].mean(0))
        print('last 10 after reversal',m[1,-10:].mean(0))
        print('feedback count before 3 consecutive mean MAEs below .025 after reversal (40=none)',
              [next((i for i in range(38) if max(col[i:i+3])<.025),40) for col in m[1].T])
