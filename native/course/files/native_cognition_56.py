"""第56课：NumPy REINFORCE，阈值位于 [0,1]，三次二值观察。"""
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

if __name__=='__main__':
    models=[train(s) for s in range(3)]
    print('parameters',sum(w.size for w in models[0]),'3 seeds × 1200 batches × 512 tasks')
    print('MAE after 3 probes, 20000 tasks per row; lower is better')
    r=np.random.default_rng(5600)
    cue=r.choice([-1.,1.],20000)
    for k in (5,12,1):
        u=r.beta(1,k,len(cue))
        h=np.where(cue<0,u,1-u)
        for flip in ([1,-1,0] if k==5 else [1]):
            def score(p,mode):
                return episode(p,np.random.default_rng(561),h,flip*cue,mode)[0].mean()
            scores=[score(p,'greedy') for p in models]
            print(f'Beta(1,{k}) mirrored, cue x{flip}: random={score(models[0],"random"):.6f} bisect={score(models[0],"bisect"):.6f} net={np.mean(scores):.6f} seeds={np.round(scores,6)}')
    for p in models:
        X=np.array([[-1,0,1,1,0],[1,0,1,1,0]])
        print('first probes left/right',A[(np.tanh(X@p[0]+p[1])@p[2]+p[3]).argmax(1)])
