"""第71课。OPENBLAS_NUM_THREADS=1 python native_cognition_71.py。仅依赖NumPy。"""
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

def trial(args):
    seed,K=args
    w=init(seed)
    a=[0]*4
    b=[0]*4
    for t in range(1,601):
        g=grad(w,*inputs(sample(700000+seed*1000+t,96,24,.05)),K)
        for i,d in enumerate(g):
            a[i]=.9*a[i]+.1*d
            b[i]=.999*b[i]+.001*d*d
            w[i]-=.006*a[i]/(1-.9**t)/(np.sqrt(b[i]/(1-.999**t))+1e-8)
    return [evaluate(w,*inputs(sample(79000+seed+10*i,500,96,rate))) for i,rate in enumerate([.05,.2])]

if __name__=='__main__':
    from multiprocessing import Pool
    ks=[0,1,4,8,24]
    with Pool(3) as pool:
        results=np.array(pool.map(trial,[(s,k) for k in ks for s in range(3)])).reshape(5,3,2,6,2)
    print('3 seeds, 600 steps x 96 streams x 24 inputs. Random audit once per four steps. K=0 readout only.')
    for i,rate in enumerate([.05,.2]):
        print('flip',rate,'current error % for input histories 1 2 4 8 16 full; full next error %; full current error by seed')
        for k,d in zip(ks,results[:,:,i]):
            print('K',k,d.mean(0)[:,0].round(3),round(d.mean(0)[-1,1],3),d[:,-1,0].round(3))
