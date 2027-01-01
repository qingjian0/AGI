"""第57课。沿用第56课训练器，另加手写贝叶斯状态估计。运行 OPENBLAS_NUM_THREADS=1 python native_cognition_57.py"""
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

def test(p,seed):
    r=np.random.default_rng(seed)
    n=1000
    post=np.full((n,3),1/3)
    results=[]
    for stage in [0,1,2,0]:
        losses=[]
        modes=[]
        for _ in range(40):
            cue=r.choice([-1.,1.],n)
            u=r.beta(1,5,n)
            h=r.random(n) if stage==2 else np.where(cue*(-1 if stage==1 else 1)<0,u,1-u)
            # 仅模拟器知道阶段与h；策略只接收方向提示和比较结果。
            prior=.94*post+.02
            mode=prior.argmax(1)
            modes.append(mode)
            use=np.where(mode==1,-cue,cue)
            lo=np.zeros(n)
            hi=np.ones(n)
            for i in range(3):
                X=np.column_stack([use,lo,hi,hi-lo,lo*0+i/2])
                act=A[(np.tanh(X@p[0]+p[1])@p[2]+p[3]).argmax(1)]
                q=lo+np.where(mode==2,.5,act)*(hi-lo)
                bit=q>h
                hi=np.where(bit,q,hi)
                lo=np.where(bit,lo,q)
            losses.append([episode(p,r,h,cue,m)[0].mean() for m in ('bisect','greedy')]
                          +[np.abs((lo+hi)/2-h).mean()])
            # 对齐提示方向，三种已知分布在观测区间上的概率质量。
            l=np.where(cue<0,lo,1-hi)
            b=np.where(cue<0,hi,1-lo)
            likelihood=np.column_stack([(1-l)**5-(1-b)**5,b**5-l**5,b-l])
            post=prior*likelihood
            post/=post.sum(1,keepdims=True)
        correct=np.array(modes)==stage
        # 连续三次选对的首个窗口开始前，已完成的任务数。未达到记40。
        ok=correct[:-2]&correct[1:-1]&correct[2:]
        delay=np.where(ok.any(0),ok.argmax(0),40)
        results.append((np.array(losses),delay,correct))
    return results

if __name__=='__main__':
    runs=[test(train(s),5700+s) for s in range(3)]
    print('3 seeds x 1000 streams x 4 phases x 40 tasks; 3 probes/task')
    print('MAE: bisect frozen adaptive; adaptive first/last10; delay median/p90; misses; last10 mode accuracy')
    for name,group in zip(['valid','reversed','uniform','restored'],zip(*runs)):
        L,D,C=zip(*group)
        L=np.mean(L,axis=0)
        D=np.concatenate(D)
        print(name,*np.round(L.mean(0),6),round(L[0,2],6),round(L[-10:,2].mean(),6),
              np.percentile(D,[50,90]),sum(D==40),round(np.mean(np.array(C)[:,-10:]),5))
