"""第65课。OPENBLAS_NUM_THREADS=1 python native_cognition_65.py。按四步一组在线选择一次核验。"""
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
def stream(r,n,jitter):
    truth=r.choice([-1.,1.],(7,n,1))
    perm=r.random((7,n,3)).argsort(2)
    start=r.integers(19,45,(n,1)) if jitter else np.full((n,1),32)
    for t in range(96):
        during=(t>=start)&(t<start+32)
        p=np.broadcast_to([.95,.9,.85],(7,n,3)).copy()
        p[0]=1
        p[1]=.8
        p[2]=np.where(during,[.02,.05,.95],p[2])
        truth[3]*=np.where(t==start,-1,1)
        p[4]=[.98,.5,.05]
        u=np.clip((t-16)/60,0,1)
        p[5]=[.98-.96*u,.95-.85*u,.9]
        x=truth*np.where(r.random(p.shape)<np.take_along_axis(p,perm,2),1.,-1.)
        x[6]=np.where(during,-truth[6],x[6])
        yield x.reshape(-1,3),truth.reshape(-1)

def simulate(w,net,theta,seed,n,training=False,jitter=True):
    # 同一批输入对全部策略回放，分数在获得核验之前计算。
    r=np.random.default_rng(seed)
    rand=np.random.default_rng(seed+900000)
    k=len(theta) if training else 5
    N=7*n
    a=np.zeros((k*N,3))
    m=np.zeros(k*N)
    last=m.copy()
    errors=np.zeros((k,7))
    counts=np.zeros((k,N),int)
    timing=np.zeros((k,4))
    for t,(raw,y) in enumerate(stream(r,n,jitter)):
        j=t%4
        if j==0:
            free=np.ones((k,N),bool)
            offset=rand.integers(4,size=N)
        x=np.tile(raw,(k,1))
        b,_=predict(net,features(x,a))
        obs=(x*b).mean(1)
        m+=gate(w,m,obs,last)[0]*(obs-m)
        errors+=((1-np.sign(m.reshape(k,N))*y)/2).reshape(k,7,n).mean(2)
        F=np.stack([np.ones_like(m),abs(m),abs(obs),abs(obs-last),
                    abs(x.mean(1)),(x*a).mean(1),obs*m],1).reshape(k,N,7)
        if training:
            ask=(F*theta[:,None,:]).sum(2)>0
        else:
            ask=np.stack([offset==j,np.zeros(N,bool),abs(m.reshape(k,N)[2])<.45,
                          F[3]@theta[0]>0,np.ones(N,bool)])
        ask=free & (ask | (j==3))
        counts+=ask
        timing[:,j]+=ask.sum(1)
        free &= ~ask
        idx=ask.ravel()
        a[idx]=.65*a[idx]+.35*x[idx]*np.tile(y,k)[idx,None]
        last=obs
    assert np.all(counts==24)
    return errors*100/96,timing/(24*N)

def optimize(w,net,seed):
    # 交叉熵法。按七类任务的平均错误率选择精英策略。
    r=np.random.default_rng(650+seed)
    mu=np.zeros(7)
    sd=np.ones(7)
    for i in range(12):
        candidates=r.normal(mu,sd,(16,7))
        candidates[0]=mu
        loss,_=simulate(w,net,candidates,70000+100*seed+i,12,True)
        elite=candidates[loss.mean(1).argsort()[:4]]
        mu=elite.mean(0)
        sd=elite.std(0)+.1
    return mu[None,:]

if __name__=='__main__':
    print('Error %; random, periodic-last, uncertainty, learned, periodic-first. Each 24/96.')
    runs=[]
    for seed in range(3):
        w=fit_gate(seed)
        net=train_source(seed)
        theta=optimize(w,net,seed)
        print('theta',theta)
        runs.append([simulate(w,net,theta,80000+seed+100*i,250,jitter=bool(i))
                     for i in range(2)])
    for i in range(2):
        d=np.array([run[i][0] for run in runs])
        print('random change times',bool(i),'3 seeds x 250 streams per case')
        for case,row in zip(cases,d.mean(0).T): print(case,row.round(4))
        print('macro by seed',d.mean(2).round(4),'mean',d.mean((0,2)).round(4))
        print('learned audit time fractions',np.mean([run[i][1][3] for run in runs],0))
