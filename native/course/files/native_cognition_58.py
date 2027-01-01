"""第58课。NumPy，沿用第56课动作网络。OPENBLAS_NUM_THREADS=1 python native_cognition_58.py"""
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

def evaluate(p,w,seed,k):
    r=np.random.default_rng(58000+seed)
    n=1000
    post=np.full((n,3),1/3)
    x=np.zeros((n,16))
    rows=[]
    for s in (0,1,2,0):
        for _ in range(40):
            h,c=world(r,np.full(n,s),k)
            prior=.94*post+.02
            actions=[prior.argmax(1)]+[(np.tanh(u@w[0]+w[1])@w[2]+w[3]).argmin(1)
                                       for u in (x,np.zeros_like(x))]
            row=[]
            for j,m in enumerate(actions):
                err,l,b=probe(p,h,c,m)
                row.append(err.mean())
                if j==0:
                    post=prior*np.column_stack([(1-l)**5-(1-b)**5,b**5-l**5,b-l])
                    post/=post.sum(1,keepdims=True)
                elif j==1:
                    x=update(x,l,b)
            rows.append(row)
    return np.array(rows).reshape(4,40,3).mean(1)

if __name__=='__main__':
    runs=[]
    for seed in range(3):
        p=train(seed)
        w=fit(p,seed)
        runs.append([evaluate(p,w,seed,k) for k in (5,2)])
    print('3 seeds; 1000 streams x 160 tasks per seed per condition. MAE: Bayes57, learned, cleared every task')
    for k,data in zip([5,2],np.array(runs).transpose(1,0,2,3)):
        print('Beta(1,k), k =',k,'; phases valid/reverse/uniform/restored')
        print(data.mean(0).round(6))
        print('seed means',data.mean(1).round(6))
        print('overall',data.mean((0,1)).round(6))
