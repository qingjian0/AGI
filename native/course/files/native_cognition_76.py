"""第76课：合成错误归因。OPENBLAS_NUM_THREADS=1 python native_cognition_76.py"""
import numpy as np
from itertools import product
labels=['wrong_initial','changed','one_off','wrong_context','hidden_factor','interaction']
# t=档案/现在，c=情境，h=候选条件开关，x,y=输入位。
# 旧回答统一为0，所有案例都以收到一次1开场。one_off的真实值仍为0。
def rules(q):
    t,c,h,x,y=np.asarray(q).T
    return np.stack([np.ones_like(t),t,0*t,c,h,x^y])
event=np.array([1,1,1,1,0])
queries=np.vstack([event,event^np.eye(5,dtype=int)])
grid=np.array(list(product([0,1],repeat=5)))
grid=grid[~(grid[:,None,:]==queries).all(2).any(1)]
assert len(grid)==26
read=rules(queries)
target=rules(grid)
def entropy(p):
    p=np.clip(p,1e-12,1-1e-12)
    return -p*np.log2(p)-(1-p)*np.log2(1-p)
def trial(seed,noise):
    r=np.random.default_rng(seed)
    # 已标注模拟案例估计各原因下的读数分布，不直接使用测试标签。
    cal=(r.random((600,6,6))<noise)^read.astype(bool)
    likelihood=(cal.sum(0)+1)/602
    cause=np.repeat(np.arange(6),500)
    n=len(cause)
    r.shuffle(cause)
    flips=r.random((12,n))<noise
    random=r.integers(6,size=(12,n))
    results=[]
    for method in ['random','cycle','active','no_archive','repeat']:
        post=np.full((n,6),1/6)
        rows=[]
        for step in range(13):
            if step in (0,3,6,12):
                guess=post.argmax(1)
                # 两个常量版本，按后验支持度选择查询条件下的版本。
                pred=post@target>.5
                truth=target[cause]
                single=(post@target.mean(1)>.5)[:,None]
                past=grid[:,0]==0
                time_only=np.empty_like(pred)
                for group in (past,~past):
                    time_only[:,group]=(post@target[:,group].mean(1)>.5)[:,None]
                rows.append([np.mean(guess==cause),np.mean(pred!=truth),
                             np.mean(single!=truth),np.mean(truth!=1),np.mean(truth!=0),
                             np.mean(pred[:,past]!=truth[:,past]),np.mean(pred[:,~past]!=truth[:,~past]),
                             *[np.mean(guess[cause==j]==j) for j in range(6)],np.mean(time_only!=truth),np.mean(target[guess]!=truth)])
            if step==12:break
            if method=='cycle': q=np.full(n,step%6)
            elif method=='random':q=random[step]
            elif method=='repeat':q=np.zeros(n,int)
            else:
                info=entropy(post@likelihood)-post@entropy(likelihood)
                if method=='no_archive':info[:,1]=-np.inf
                q=info.argmax(1)
            obs=read[cause,q]^flips[step]
            L=likelihood[:,q].T
            post*=np.where(obs[:,None],L,1-L)
            post/=post.sum(1,keepdims=True)
        results.append(rows)
    return results
if __name__=='__main__':
    print('5 seeds x 3000 balanced cases; 26 held-out combinations. Percent.')
    print('Rows: budget 0/3/6/12. Columns: attribution accuracy, conditional error, single error, overwrite error, retain error, past error, current error')
    print('attribution by cause order',labels)
    for noise in [.05,.2]:
        data=100*np.array([trial(7600+i,noise) for i in range(5)])
        print('noise',noise)
        for name,d in zip(['random','cycle','active','no_archive','repeat'],data.transpose(1,0,2,3)):
            print(name,d.mean(0)[:,:7].round(2))
            print('12 time-only error, hard rule error',d.mean(0)[-1,13:].round(3))
            print('12 by cause',d.mean(0)[-1,7:13].round(2),'accuracy seeds',d[:,-1,0].round(2))
