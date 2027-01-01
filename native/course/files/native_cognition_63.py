"""第63课。OPENBLAS_NUM_THREADS=1 python native_cognition_63.py。沿用第56课动作网络。"""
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

names=['fixed','error','uncertainty','learned','two_time','consolidate']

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

def run(p,w,seed,noisy,k):
    r=np.random.default_rng(6100+seed)
    n=500
    ends=r.integers(32,49,(n,4)).cumsum(1)
    base=r.integers(2,size=n)
    m=np.zeros((6,n))
    last=m.copy()
    fast=np.zeros(n)
    slow=np.zeros(n)
    hist=[]
    for t in range(208):
        phase=(t>=ends).sum(1)
        s=np.where(phase==3,2,base^(phase==1))
        if noisy and t==15: s=1-s
        h,c=world(r,s,k)
        action=np.where(abs(m)<.45,2,(m<0).astype(int))
        err,l,b=probe(p,np.tile(h,6),np.tile(c,6),action.ravel())
        y=(1.5*(1-l-b)).reshape(6,n)
        a=np.full_like(m,.3)
        a[1]=np.clip(.1+.35*abs(y[1]-m[1]),.1,.9)
        a[2]=.15+.65*np.maximum(0,1-abs(m[2]))
        a[3]=gate(w,m[3],y[3],last[3])[0]
        a[5]=np.where(y[5]*last[5]>0,.5,.04)
        m+=a*(y-m)
        fast+=.7*(y[4]-fast)
        slow+=.1*(y[4]-slow)
        m[4]=.6*fast+.4*slow
        last=y
        hist.append((err.reshape(6,n),action,a[3].mean()))
    e=np.stack([q[0] for q in hist],-1)
    modes=np.stack([q[1] for q in hist],-1)
    def after(j):
        return np.take_along_axis(e,ends[None,:,j,None]+np.arange(6),axis=2).mean((1,2))
    return np.stack([e.mean((1,2)),after(0),after(1),e[:,:,16:21].mean((1,2)),
        (modes[:,:,16:21]!=modes[:,:,15:16]).any(2).mean(1)],1),hist[15][2]

if __name__=='__main__':
    results=[]
    for seed in range(3):
        p=train(seed)
        w=fit_gate(seed)
        runs=[run(p,w,seed,noise,k) for noise,k in [(False,5),(True,5),(False,2)]]
        results.append([row for row,a in runs])
        print('learned mean gate task16 clean/anomaly/weak',[round(float(a),4) for row,a in runs])
    print('3 seeds x 500 streams x 208 tasks per condition. MAE overall, first6 reversal, first6 return, tasks17-21, any action change from task16 during 17-21')
    for label,d in zip(['clean','anomaly16','weak'],np.array(results).transpose(1,0,2,3)):
        print(label)
        for name,row in zip(names,d.mean(0)): print(name,row.round(6))
        print('seed overall',d[:,:,0].round(6))
