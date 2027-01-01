"""第66课。OPENBLAS_NUM_THREADS=1 python native_cognition_66.py。仅需NumPy。"""
import numpy as np
from itertools import product,permutations
N=5
pairs=list(permutations(range(N),2))
def graphs():
    out=[]
    for par in product(range(N),repeat=N):
        if sum(i==p for i,p in enumerate(par))!=1: continue
        g=np.zeros((N,N),bool)
        for i,p in enumerate(par):
            if i!=p:g[p,i]=1
        reach=g.copy()
        for _ in range(N): reach |= reach@g
        if not reach.trace(): out.append(g)
    return np.array(out)
def simulate(gs):
    # 开启一个节点，可选强制关闭另一节点。未干预的节点按父节点的逻辑或更新。
    def run(i,off=None):
        x=np.zeros((len(gs),N),bool)
        x[:,i]=1
        for _ in range(N):
            x|=np.einsum('bi,bij->bj',x,gs)
            if off is not None:x[:,off]=0
        return x
    single=np.stack([run(i)[:,j] for i,j in pairs],axis=1)
    double=np.concatenate([run(i,j)[:,[k for k in range(N) if k not in (i,j)]]
                           for i,j in pairs],axis=1)
    return single,double
G=graphs()
A,T=simulate(G)
assert len(G)==625 and len(np.unique(A,axis=0))==625
def extra():
    # 每棵树增加一条无环且不属于原传递闭包的边，去重后抽样。
    out=[]
    for g,row in zip(G,A):
        for u,(i,j) in enumerate(pairs):
            if not row[u] and not row[pairs.index((j,i))]:
                h=g.copy()
                h[i,j]=1
                out.append(h)
    return np.unique(out,axis=0)

def trial(test,noise,seed):
    rng=np.random.default_rng(seed)
    n=400
    truth=rng.integers(len(test),size=n)
    actual,target=simulate(test[truth])
    flips=rng.random((n,16))<noise
    order=rng.random((n,len(pairs))).argsort(1)
    ids=np.arange(n)
    out=[]
    for method in ['fixed','random','active']:
        post=np.full((n,len(G)),1/len(G))
        scores=[]
        for t in range(16):
            if method=='active':
                # 对称读数噪声下，预测概率最接近1/2的实验有最大单步信息增益。
                act=abs(post@A-.5).argmin(1)
            elif method=='random': act=order[:,t]
            else: act=np.full(n,t)
            observed=actual[ids,act]^flips[:,t]
            p=np.where(A[:,act].T==observed[:,None],1-noise,noise)
            post*=p
            post/=post.sum(1,keepdims=True)
            if t in (3,7,11,15):
                pred=post@T
                # 平衡准确率防止全猜关闭；预测评分使用无噪声双干预结果。
                hit=np.where(np.abs(pred-.5)<1e-12,.5,pred>.5)
                bal=(hit[target].mean()+1-hit[~target].mean())/2
                exact=(G[post.argmax(1)]==test[truth]).all((1,2)).mean()
                scores.append([exact,bal])
        out.append(scores)
    return np.array(out)
if __name__=='__main__':
    print('400 worlds sampled with replacement per seed, 3 seeds, 60 double-intervention outputs/world')
    for label,test in [('tree',G),('extra-edge',extra())]:
        print(label,len(test),'possible graphs')
        for noise in [.02,.15]:
            data=np.array([trial(test,noise,6600+i) for i in range(3)])*100
            print('readout flip',noise,'columns budgets 4 8 12 16')
            for method,d in zip(['fixed','random','active'],data.transpose(1,0,2,3)):
                print(method,'exact',d.mean(0)[:,0].round(2),'balanced',d.mean(0)[:,1].round(2),
                      'budget12 balanced by seed',d[:,2,1].round(2))
