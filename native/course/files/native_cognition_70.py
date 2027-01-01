"""第70课。OPENBLAS_NUM_THREADS=1 python native_cognition_70.py。仅依赖 NumPy。"""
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

def run(w,data,mode='learn',training=False,reset=False,timing=None):
    obs,y,coins,slots=data
    T,n,_=obs.shape
    h=np.zeros((n,D))
    feedback=np.zeros(n)
    cache=[]
    count=np.zeros(n)
    errors=[]
    for t in range(T):
        j=t%4
        if j==0: free=np.ones(n,bool)
        if reset: h.fill(0)
        x=np.column_stack((obs[t],feedback,free,np.full(n,j/3),abs(feedback),np.full(n,j==0),np.ones(n)))
        before=h
        h=np.tanh(x@w[0]+before@w[1])
        z=h@w[2]+w[3]
        pred=np.tanh(z[:,:2])
        targets=y[t:t+2].T
        errors.append((np.sign(pred)!=targets).mean(0))
        p=1/(1+np.exp(-z[:,2]))
        choices={'learn':coins[t]<p,'random':slots[t//4]==j,'early':j==0,
                 'late':j==3,'uncertain':abs(pred[:,0])<.55,'none':False}
        ask=free & (choices[mode] | ((j==3) and mode!='none'))
        if training:
            score=(ask.astype(float)-p)*free*(j!=3)*(mode=='learn')
            cache.append((x,before,h,pred,targets,score))
        feedback=ask*y[t]  # 本步已评分，核验只能影响未来
        count+=ask
        if timing is not None: timing[j]+=ask.sum()
        free &= ~ask
    assert np.all(count==(0 if mode=='none' else T//4))
    if not training:return np.mean(errors,0)*100
    # 预测损失的直接梯度 + 离散核验动作的策略梯度，固定轨迹反传。
    G=[np.zeros_like(q) for q in w]
    dh=np.zeros_like(h)
    future=np.zeros(n)
    for x,before,h,pred,target,score in reversed(cache):
        diff=pred-target
        dz=np.empty((n,3))
        dz[:,:2]=diff*(1-pred**2)*[1,.5]
        dz[:,2]=score*(future-future.mean())
        future=.5*diff[:,0]**2+.25*diff[:,1]**2+future
        G[2]+=h.T@dz
        G[3]+=dz.sum(0)
        dh=(dh+dz@w[2].T)*(1-h*h)
        G[0]+=x.T@dh
        G[1]+=before.T@dh
        dh=dh@w[1].T
    return [g/(T*n) for g in G]

def train(seed,mode):
    w=init(seed)
    a=[0]*4
    b=[0]*4
    for t in range(1,601):
        g=run(w,sample(700000+seed*1000+t,96,24,.05),mode,True)
        for i,d in enumerate(g):
            a[i]=.9*a[i]+.1*d
            b[i]=.999*b[i]+.001*d*d
            w[i]-=.006*a[i]/(1-.9**t)/(np.sqrt(b[i]/(1-.999**t))+1e-8)
    return w

if __name__=='__main__':
    names=['learn','random','early','late','uncertain','none','reset','trained_random']
    results=[]
    times=np.zeros((2,4))
    for seed in range(3):
        w=train(seed,'learn')
        ctrl=train(seed,'random')
        if seed==0:
            print('parameters',sum(q.size for q in w))
        per=[]
        for i,rate in enumerate([.05,.2]):
            data=sample(79000+seed+10*i,500,96,rate)
            run(w,data,timing=times[i])
            per.append([run(w,data,m) for m in names[:6]]+
                       [run(w,data,reset=True),run(ctrl,data,'random')])
        results.append(per)
    for rate,d in zip([.05,.2],np.array(results).transpose(1,0,2,3)):
        print('audit fractions',times[int(rate>.1)]/36000)
        print('flip',rate,'current / next error %, then per-seed current error')
        for name,row in zip(names,d.transpose(1,0,2)):
            print(name,row.mean(0).round(3),row[:,0].round(3))
