"""第64课。OPENBLAS_NUM_THREADS=1 python native_cognition_64.py。第63课的门在原模拟器上重新训练。"""
import numpy as np
def world(r,s,k):
    c=r.choice([-1.,1.],len(s))
    u=r.beta(1,k,len(s))
    return np.where(s==2,r.random(len(s)),np.where(c*(1-2*s)<0,u,1-u)),c

def gate(w,m,y,last):
    X=np.stack([m*y,y*last,m*last,m*m,y*y,np.ones_like(y)],1)
    z=np.tanh(X@w[0])
    a=1/(1+np.exp(-(z@w[1]+w[2])))
    return a,(X,z,a,m,y,last)

def lossgrad(w,Y):
    # 用当前及过去观察预测下一条观测。反向传播穿过整段记忆更新。
    m=np.zeros(Y.shape[1])
    last=m
    cache=[]
    loss=0
    for y,target in zip(Y[:-1],Y[1:]):
        a,c=gate(w,m,y,last)
        m=m+a*(y-m)
        d=m-target
        loss+=.5*d@d
        cache.append((c,d))
        last=y
    G=[np.zeros_like(q) for q in w]
    g=0
    for (X,z,a,m,y,last),d in reversed(cache):
        g=g+d
        v=g*(y-m)*a*(1-a)
        G[2]+=v.sum()
        G[1]+=z.T@v
        dz=v[:,None]*w[1]*(1-z*z)
        G[0]+=X.T@dz
        dx=dz@w[0].T
        g=g*(1-a)+dx[:,0]*y+dx[:,2]*last+dx[:,3]*2*m
    n=Y[1:].size
    return loss/n,[q/n for q in G]

def fit_gate(seed):
    r=np.random.default_rng(630+seed)
    w=[r.normal(0,.4,(6,12)),r.normal(0,.25,12),np.array(-1.)]
    a=[0]*3
    v=[0]*3
    for t in range(1,401):
        s=r.integers(3,size=128)
        seq=[]
        for i in range(33):
            s=np.where(r.random(128)<.07,r.integers(3,size=128),s)
            state=np.where(r.random(128)<.025,r.integers(3,size=128),s)
            h,c=world(r,state,5)
            # 三次二分得到的区间中点，训练中不使用环境标签
            seq.append(3*c*((np.floor(8*h)+.5)/8-.5))
        Y=np.array(seq)
        loss,G=lossgrad(w,Y)
        if t==1:
            direction=[r.normal(size=q.shape) for q in w]
            def f(e): return lossgrad([q+e*d for q,d in zip(w,direction)],Y)[0]
            diff=abs((f(1e-5)-f(-1e-5))/2e-5-sum((g*d).sum() for g,d in zip(G,direction)))
            assert diff<1e-6
            print('seed',seed,'directional gradient absolute error',diff)
        for j,g in enumerate(G):
            a[j]=.9*a[j]+.1*g
            v[j]=.999*v[j]+.001*g*g
            w[j]-=.012*a[j]/(1-.9**t)/(np.sqrt(v[j]/(1-.999**t))+1e-8)
    return w

def features(x,a):
    agreement=(x*x.sum(1,keepdims=True)-1)/2
    return np.stack([a,agreement,a*agreement,x*(x*a).mean(1,keepdims=True),np.ones_like(a)],2)

def predict(w,F):
    z=np.tanh(F@w[0])
    return np.tanh(z@w[1]),z

def train_source(seed):
    r=np.random.default_rng(6400+seed)
    w=[r.normal(0,.3,(5,12)),r.normal(0,.3,12)]
    v=[0,0]
    g=[0,0]
    n=256
    for t in range(1,1601):
        if t%64==1:
            a=np.zeros((n,3))
            p=r.uniform(.55,.99,(n,3))
        if t%64==33:
            p=np.where(r.random(p.shape)<.5,r.uniform(.01,.99,p.shape),p)
        # 由模拟器提供训练标签，推理时只看过去抽查
        y=r.choice([-1.,1.],(n,1))
        x=y*np.where(r.random(p.shape)<p,1.,-1.)
        F=features(x,a)
        b,z=predict(w,F)
        d=(b-x*y)/b.size
        G=[F.reshape(-1,5).T@((d[:,:,None]*w[1])*(1-z*z)).reshape(-1,12),
           z.reshape(-1,12).T@d.ravel()]
        for j in range(2):
            g[j]=.9*g[j]+.1*G[j]
            v[j]=.999*v[j]+.001*G[j]**2
            w[j]-=.01*g[j]/(1-.9**t)/(np.sqrt(v[j]/(1-.999**t))+1e-8)
        if t%4==0: a=.65*a+.35*x*y
    return w

cases=['clean','random','mislead','switch','conflict','drift','common_error']
def test(seed,w,net,case):
    r=np.random.default_rng(64100+seed)
    n=1000
    truth=r.choice([-1.,1.],(n,1))
    perm=r.random((n,3)).argsort(1)
    a=np.zeros((n,3))
    prior=np.full((n,3),.8)
    m=np.zeros((6,n))
    last=m.copy()
    errors=[]
    for t in range(96):
        p=[.95,.9,.85]
        if case=='clean': p=[1,1,1]
        if case=='random': p=[.8,.8,.8]
        if case=='mislead' and 32<=t<64: p=[.02,.05,.95]
        if case=='switch' and t==32: truth=-truth
        if case=='conflict': p=[.98,.5,.05]
        if case=='drift':
            u=np.clip((t-16)/60,0,1)
            p=[.98-.96*u,.95-.85*u,.9]
        x=truth*np.where(r.random((n,3))<np.array(p)[perm],1.,-1.)
        if case=='common_error' and 32<=t<64: x=-truth*np.ones_like(x)
        b,_=predict(net,features(x,a))
        blind,_=predict(net,features(x,0*a))
        obs=np.stack([x.mean(1),(x*a).mean(1),(x*b).mean(1),
                      (x*blind).mean(1),(x*prior).mean(1),(x*b).mean(1)])
        rate=gate(w,m.ravel(),obs.ravel(),last.ravel())[0].reshape(m.shape)
        rate[-1]=1
        m+=rate*(obs-m)
        last=obs
        errors.append(((1-np.sign(m)*truth.T)/2).mean(1))
        if (t+1)%4==0:
            a=.65*a+.35*x*truth
            prior=.65*prior+.35*x*truth
    e=np.array(errors)
    return np.stack([e.mean(0),e[32:40].mean(0),e[48:64].mean(0)])

if __name__=='__main__':
    runs=[]
    for seed in range(3):
        w=fit_gate(seed)
        net=train_source(seed)
        runs.append([test(seed,w,net,c) for c in cases])
    print('Error %, tie costs 0.5; 3 seeds x 1000 streams x 96 steps per case')
    print('columns: 63mean, auditEMA+63, learned+63, learnedNoAudit+63, positivePriorEMA+63, learnedOnly')
    for c,d in zip(cases,np.array(runs).transpose(1,0,2,3)*100):
        print(c,'overall/33-40/49-64',d.mean(0).round(3),'overall seeds',d[:,0].round(3))
    print('macro',100*np.array(runs)[:,:,0].mean((0,1)))
