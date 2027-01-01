"""第67课。OPENBLAS_NUM_THREADS=1 python native_cognition_67.py，NumPy。"""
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

def mutate():
    # 在所有树上翻转一条边。只排除环，保留冗余边。
    groups=[[],[],[]]
    for i,j in pairs:
        for k,mask in enumerate([G[:,i,j],~A[:,pairs.index((j,i))]&~A[:,pairs.index((i,j))],
                                 A[:,pairs.index((i,j))]&~G[:,i,j]]):
            h=G[mask].copy()
            h[:,i,j]=~h[:,i,j]
            groups[k].append(h)
    return [np.unique(np.concatenate(z),axis=0) for z in groups]
forest,plus,shortcut=mutate()
assert np.array_equal(plus,extra())
# 第66课新增边有些使别的边冗余。按最终图是否含冗余边分组。
original_plus=plus
keys={h.tobytes() for h in shortcut}
plus=np.array([h for h in plus if h.tobytes() not in keys])
print("overlap with lesson66",len(original_plus)-len(plus))
H=np.concatenate([G,forest,plus,shortcut])
assert len(np.unique(H,axis=0))==len(H)
X,_=simulate(H)
edges=H.sum((1,2))
# 通过所有单干预能观测到的只是可达关系
assert np.isin(np.packbits(X[-len(shortcut):],axis=1).view('V3'),
               np.packbits(A,axis=1).view('V3')).all()
def evaluate(test,seed,noise,repeats):
    r=np.random.default_rng(seed)
    n=200
    real=test[r.integers(len(test),size=n)]
    truth,held=simulate(real)
    pos=(truth[:,None,:]^(r.random((n,repeats,20))<noise)).sum(1)
    # 与读数不一致的次数。所有方法共享同一批观测和随机平局判定。
    mismatch=pos.sum(1)[:,None]+(repeats-2.*pos)@X.T
    score=mismatch+r.random(mismatch.shape)*.01
    penalty=1.5*abs(edges-4)+.1*edges
    result=[]
    for idx in [score[:,:625].argmin(1),score.argmin(1),(score+penalty).argmin(1)]:
        chosen=H[idx]
        _,pred=simulate(chosen)
        bal=.5*(pred[held].mean()+1-pred[~held].mean())
        result.append([(chosen==real).all((1,2)).mean(),bal,(edges[idx]!=4).mean(),
                       (X[idx]==truth).all(1).mean()])
    return result

if __name__=='__main__':
    print('Candidates',len(H),'tree, deletion, addition, shortcut:',*[len(g) for g in [G,forest,plus,shortcut]])
    print('3 seeds x 200 draws with replacement per setting. Rows: tree, unrestricted one edit, penalized one edit.')
    print('Columns percent: exact, double balanced accuracy, edit rate, correct reachability')
    for noise,rep in [(0,1),(.02,1),(.02,3),(.15,3)]:
        print('noise',noise,'readings',20*rep)
        for name,test in zip(['tree','delete','add','shortcut','lesson66'],[G,forest,plus,shortcut,original_plus]):
            d=np.array([evaluate(test,6700+s,noise,rep) for s in range(3)])*100
            print(name,d.mean(0).round(2),'penalized exact seeds',d[:,2,0])

def matched(test,seed,noise=.02):
    r=np.random.default_rng(seed)
    n=200
    real=test[r.integers(len(test),size=n)]
    truth,held=simulate(real)
    # 每对开关随机挑一个读数用于搜索，其余40个仅评测。
    pick=np.arange(20)*3+r.integers(3,size=20)
    keep=np.ones(60,bool)
    keep[pick]=False
    flips=r.random((n,60))<noise
    tie=r.random((n,len(H)))*.01
    out=[]
    for mixed in [False,True]:
        design=np.hstack([X,X,D[:,pick] if mixed else X])
        obs=np.hstack([truth,truth,held[:,pick] if mixed else truth])^flips
        loss=obs.sum(1)[:,None]+(1.-2*obs)@design.T+tie
        for cost in [0,.5,1.5]:
            idx=(loss+cost*abs(edges-4)).argmin(1)
            pred=D[idx][:,keep]
            y=held[:,keep]
            out.append([(H[idx]==real).all((1,2)).mean(),.5*(pred[y].mean()+1-pred[~y].mean()),(edges[idx]!=4).mean()])
    return out
if __name__=='__main__':
    D=simulate(H)[1]
    print('Paired 60 readings at 2% noise. Rows single only then mixed, each penalty 0,0.5,1.5; exact/balanced on 40 held-out/edit %')
    for label,test in [('tree',G),('lesson66',original_plus),('shortcut',shortcut),('delete',forest)]:
        d=np.array([matched(test,6800+s) for s in range(3)])*100
        print(label,d.mean(0).round(2),'paired exact per seed penalty .5',d[:,[1,4],0])
