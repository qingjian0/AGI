"""第82课。NumPy。OPENBLAS_NUM_THREADS=1 python native_cognition_82.py"""
import numpy as np
N=16
def batch(r,n,lengths):
    path=r.random((n,N)).argsort(1)
    idx=np.arange(n)
    L=r.choice(lengths,n)
    a=r.integers(N,size=(n,N))
    for j in range(N-1):
        ok=j<L
        a[idx[ok],path[ok,j]]=path[ok,j+1]
    y=path[idx,L]
    a[idx,y]=y
    b=(a+r.integers(1,N,size=a.shape))%N
    # 两条候选边，随机次序；正确边标记为 +1，错误边为 -1。
    flag=r.choice([-1.,1.],a.shape)
    left=np.where(flag>0,a,b)
    right=np.where(flag>0,b,a)
    eye=np.eye(N)
    return eye[path[:,0]],eye[left],eye[right],flag,y,L

def roll(data,w,K):
    h,A,B,f,y,L=data
    q=1/(1+np.exp(-w*f))
    P=B+q[:,:,None]*(A-B)
    dP=(q*(1-q)*f)[:,:,None]*(A-B)
    dh=np.zeros_like(h)
    out=[]
    for _ in range(K):
        prev=h
        h=(prev[:,None,:]@P)[:,0]
        dh=(dh[:,None,:]@P+prev[:,None,:]@dP)[:,0]
        change=abs(h-prev).sum(1)/2
        # 观察当前节点的候选自环概率，包含前瞻信息，单独计作停止特征。
        stay=np.diagonal(P,axis1=1,axis2=2)[np.arange(len(h)),h.argmax(1)]
        conf=h.max(1)
        X=np.stack([np.ones(len(h)),change,stay,conf],1)
        out.append((h.argmax(1)==y,h[np.arange(len(h)),y],dh[np.arange(len(h)),y],X))
    return [np.stack(v,1) for v in zip(*out)]

def fit(seed):
    r=np.random.default_rng(seed)
    w=0.
    # 只用终点标签，训练共享转移系数，训练深度8。
    for t in range(180):
        data=batch(r,128,np.arange(1,9))
        _,p,g,_=roll(data,w,8)
        w+=.25*np.mean(g[:,-1]/np.maximum(p[:,-1],1e-12))
    # 冻结转移，监督学习当前答案是否已正确。测试不读标签。
    v=np.zeros(4)
    u=np.zeros(4)
    for t in range(160):
        hit,_,_,X=roll(batch(r,128,np.arange(1,9)),w,8)
        prob=1/(1+np.exp(-(X@v)))
        v+=.6*(X*(hit-prob)[:,:,None]).mean((0,1))
        X[:,:,2]=0
        u+=.6*(X*(hit-1/(1+np.exp(-(X@u))))[:,:,None]).mean((0,1))
    return w,v,u

def test(seed,w,v,u,lengths,K):
    r=np.random.default_rng(82000+seed)
    data=batch(r,3000,lengths)
    hit,p,g,X=roll(data,w,K)
    L=data[-1]
    # 批量离线重放，步数为策略首次停止位置，不代表墙钟加速。
    def stop(mask):
        mask[:,-1]=True
        return mask.argmax(1)+1
    learned=stop(X@v>=0)
    def matched(steps):
        # 与动态策略严格等总转移步数，额外一步随机分给部分样本。
        k,rem=divmod(int(steps.sum()),len(steps))
        z=np.full(len(steps),k)
        z[r.permutation(len(z))[:rem]]+=1
        assert z.sum()==steps.sum()
        return z
    policies={str(k):np.full(len(L),k) for k in (1,2,4,8)}
    policies.update(confidence=stop(X[:,:,3]>=.95),converge=stop(X[:,:,1]<.05),
                    learned=learned,matched=matched(learned),shuffled=r.permutation(learned),
                    no_lookahead=stop(X@v-X[:,:,2]*v[2]>=0))
    policies['direct']=stop(X[:,:,2]>.5)
    policies['retrained_blind']=stop(X@u>=0)
    policies['matched_blind']=matched(policies['retrained_blind'])
    noisy=X.copy()
    noisy[:,:,2]=np.where(r.random(L.shape+(K,))<.1,1-X[:,:,2],X[:,:,2])
    policies['noisy_signal']=stop(noisy@v>=0)
    policies['cap']=np.full(len(L),K)
    return np.array([[100*hit[np.arange(len(L)),z-1].mean(),z.mean(),100*(z<L).mean()] for z in policies.values()]),list(policies),np.array([learned[L==l].mean() for l in lengths])

if __name__=='__main__':
    models=[fit(s) for s in range(3)]
    print('w,v,u',models)
    for lengths,K in [(np.arange(1,9),8),(np.arange(9,13),12)]:
        runs=[test(s,*m,lengths,K) for s,m in enumerate(models)]
        print('lengths',lengths,'cap',K,'3 x 3000 cases. Accuracy %, steps, premature %')
        for name,row in zip(runs[0][1],np.mean([a for a,b,c in runs],0)):
            print(name,row.round(4))
        print('learned steps by length',np.mean([c for a,b,c in runs],0).round(3))
