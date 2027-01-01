"""第81课。OPENBLAS_NUM_THREADS=1 python native_cognition_81.py，NumPy。"""
import numpy as np
def sample(seed,n,T,rate):
    r=np.random.default_rng(seed)
    def signs(p,size):return np.where(r.random(size)<p,-1.,1.)
    y=signs(rate,(T+1,n))
    y[0]=signs(.5,n)
    y=y.cumprod(0)
    trust=signs(.025,(T,n,3))
    trust[0]=signs(.15,(n,3))
    x=y[:-1,:,None]*trust.cumprod(0)*signs([.06,.12,.18],(T,n,3))
    return x,y,r.random((T,n)),r.integers(4,size=(T//4,n))

def run(w,data,rule,mode,train=False):
    obs,y,coins,slots=data
    T,n,_=obs.shape
    h=np.zeros((n,16))
    m=np.zeros((n,3))
    dm=np.zeros_like(m)
    eta=.65 if len(w)==4 else 1/(1+np.exp(-w[4]))
    fb=np.zeros(n)
    cache=[]
    errors=[]
    times=np.zeros(4)
    for t in range(T):
        j=t%4
        if j==0:free=np.ones(n,bool)
        x=np.column_stack((obs[t],fb,free,np.full(n,j/3),abs(fb),np.full(n,j==0),np.ones(n)))
        if t and rule!='plain': x[:,:3]*=.35+m
        before=h
        u=x@w[0]+before@w[1]
        if rule=='tanh':
            h=np.tanh(u)
            jac=1-h*h
        elif rule=='softsign':
            h=u/(1+abs(u))
            jac=(1-abs(h))**2
        else:
            inv=1/np.sqrt(1+u*u)
            h=u*inv
            jac=inv**3
        z=h@w[2]+w[3]
        pred=np.tanh(z[:,:2])
        target=y[t:t+2].T
        if not train:errors.append((np.sign(pred)!=target).mean(0))
        p=1/(1+np.exp(-z[:,2]))
        ask=free & ((coins[t]<p if mode=='learn' else slots[t//4]==j if mode=='random' else j==0)|(j==3))
        if train:cache.append((x,before,h,jac,dm*obs[t],pred,target,(ask.astype(float)-p)*free*(j!=3)*(mode=='learn')))
        times[j]+=ask.sum()
        fb=ask*y[t]
        free &= ~ask
        residual=obs[t]*fb[:,None]-ask[:,None]*m
        if len(w)>4:dm=(1-eta*ask[:,None])*dm+eta*(1-eta)*residual
        m+=eta*residual
        if j==3:assert not free.any()
    assert times.sum()==T*n//4
    if not train:return np.r_[np.mean(errors,0)*100,times[0]/times.sum()*100,eta]
    G=[np.zeros_like(q) for q in w]
    dh=future=0.
    future=np.zeros(n)
    for x,before,h,jac,dx,pred,target,score in reversed(cache):
        diff=pred-target
        dz=np.empty((n,3))
        dz[:,:2]=diff*(1-pred**2)*[1,.5]
        dz[:,2]=score*(future-future.mean())
        future=.5*diff[:,0]**2+.25*diff[:,1]**2+future
        G[2]+=h.T@dz
        G[3]+=dz.sum(0)
        dh=(dh+dz@w[2].T)*jac
        if len(w)>4:G[4]+=np.sum((dh@w[0][:3].T)*dx)
        G[0]+=x.T@dh
        G[1]+=before.T@dh
        dh=dh@w[1].T
    return [g/(T*n) for g in G]

def trial(args):
    seed,rule,adapt=args
    mode="learn"
    r=np.random.default_rng(seed)
    w=[r.normal(0,.3,(9,16)),np.linalg.qr(r.normal(size=(16,16)))[0]*.85,
       r.normal(0,.16,(16,3)),np.zeros(3)]
    if adapt:w.append(np.array(np.log(.65/.35)))
    a=[0]*5
    b=[0]*5
    for t in range(1,601):
        g=run(w,sample(700000+seed*1000+t,96,24,.05),rule,mode,True)
        for i,d in enumerate(g):
            a[i]=.9*a[i]+.1*d
            b[i]=.999*b[i]+.001*d*d
            w[i]-=.006*a[i]/(1-.9**t)/(np.sqrt(b[i]/(1-.999**t))+1e-8)
    return [run(w,sample(79000+seed+10*i,500,96,rate),rule,mode) for i,rate in enumerate([.05,.2])]

if __name__=='__main__':
    from multiprocessing import Pool
    print('451 or 452 parameters, 3 seeds x 600 updates x 96 sequences x 24 steps. 24 audits per 96 test steps.')
    print('rows normal/fast: current error %, next error %, first-slot audit %, eta, then current errors by seed')
    with Pool(3) as pool:
        for rule in ['tanh','softsign','smooth']:
            for adapt in [False,True]:
                d=np.array(pool.map(trial,[(s,rule,adapt) for s in range(3)]))
                assert np.isfinite(d).all()
                print(rule,adapt,d.mean(0).round(4),d[:,:,0].T.round(4),'eta seeds',d[:,0,3].round(4),flush=True)
