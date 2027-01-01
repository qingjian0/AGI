"""第62课。运行 OPENBLAS_NUM_THREADS=1 python native_cognition_62.py。沿用第56课动作网络。"""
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

names=['collapse','MAP','mix','probe','delay','probe_delay']
def run(p,seed,noisy):
    r=np.random.default_rng(6100+seed)
    n=500
    ends=r.integers(32,49,(n,4)).cumsum(1)
    base=r.integers(2,size=n)
    m=len(names)
    post=np.full((m,n,3),1/3)
    saved=np.full((m,n),2)
    pending=saved.copy()
    hist=[]
    for t in range(208):
        phase=(t>=ends).sum(1)
        s=np.where(phase==3,2,base^(phase==1))
        if noisy and t==15: s=1-s
        h,c=world(r,s,5)
        prior=.94*post+.02
        # 根据提示方向统一坐标；网络使用正向、反向、等分三种动作。
        lo=np.zeros((m,n))
        hi=lo+1
        for i in range(3):
            def action(sign):
                x=np.stack([np.broadcast_to(c*sign,lo.shape),lo,hi,hi-lo,lo*0+i/2],-1)
                return A[(np.tanh(x@p[0]+p[1])@p[2]+p[3]).argmax(-1)]
            acts=np.stack([action(1),action(-1),lo*0+.5],-1)
            a=np.take_along_axis(acts,saved[...,None],axis=-1)[...,0]
            a[2]=(prior[2]*acts[2]).sum(-1)
            # 不确定时把首次探测放在中点，区分方向相反的两个分布。
            if i==0:
                for j in [3,5]:
                    a[j,prior[j].max(-1)<.8]=.5
            q=lo+a*(hi-lo)
            bit=q>h
            hi=np.where(bit,q,hi)
            lo=np.where(bit,lo,q)
        l=np.where(c<0,lo,1-hi)
        b=np.where(c<0,hi,1-lo)
        prob=prior*np.stack([(1-l)**5-(1-b)**5,b**5-l**5,b-l],-1)
        post=prob/prob.sum(-1,keepdims=True)
        best=post.argmax(-1)
        post[0]=np.eye(3)[best[0]]
        # 后验立即更新。延迟组只在连续两次相同判断时改写持久策略索引。
        old=saved.copy()
        saved[:4]=best[:4]
        saved[4:]=np.where(best[4:]==pending[4:],best[4:],saved[4:])
        pending=best.copy()
        hist.append((abs(h-(lo+hi)/2),saved.copy(),saved!=old))
    err,mode,change=[np.stack(a,axis=-1) for a in zip(*hist)]
    def take(x,offset,len_):
        return np.take_along_axis(x,offset[None,:,None]+np.arange(len_),axis=2)
    # 首次持续反转后的连续三次正确判定，计至三次中第一次，21表示未达标。
    hit=take(mode,ends[:,0],20)==(1-base)[None,:,None]
    ok=hit[:,:,:-2]&hit[:,:,1:-1]&hit[:,:,2:]
    delay=np.where(ok.any(-1),1+ok.argmax(-1),21)
    return np.stack([err.mean((1,2)),take(err,ends[:,1],6).mean((1,2)),
        change[:,:,15:21].any(-1).mean(1),np.median(delay,axis=1),
        (delay<=5).mean(1),err[:,:,16:21].mean((1,2))],1)

if __name__=='__main__':
    runs=[]
    for seed in range(3):
        p=train(seed)
        runs.append([run(p,seed,k) for k in [False,True]])
    print('3 seeds x 500 paired streams x 208 tasks; 3 probes/task')
    print('overall MAE | first6 return MAE | any stored-index change tasks16-21 | mean of seed median delays | stable by 5 | MAE tasks17-21')
    print('mix: index recorded for diagnostics only')
    for label,data in zip(['clean','anomaly16'],np.array(runs).transpose(1,0,2,3)):
        print(label)
        for name,row in zip(names,data.mean(0)):
            print(name,row.round(6))
        print('overall MAE by seed',data[:,:,0].round(7))
