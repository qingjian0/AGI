"""Active tests during lesson 158's ambiguous interval. Run with Python + NumPy."""
import numpy as np,json
# P(reading=1 | false alarm, real change). First sensor stuck during conflict.
P=np.array([[.98,.98],[.5,.5],[.25,.75],[.05,.95]])
C=np.array([1,1,1,3])
N=10000
def entropy(p):
    p=np.clip(p,1e-14,1-1e-14)
    return -p*np.log2(p)-(1-p)*np.log2(1-p)
def choose(q,b,mode,r):
    possible=C<=b[:,None]
    pred=P[:,0]+q[:,None]*(P[:,1]-P[:,0])
    if mode=='random': score=r.random(pred.shape)
    elif mode=='repeat': return np.zeros(len(q),int)
    elif mode=='uncertain': score=entropy(pred)
    else:
        conditional=(1-q[:,None])*entropy(P[:,0])+q[:,None]*entropy(P[:,1])
        score=(entropy(pred)-conditional)/C
    return np.where(possible,score,-np.inf).argmax(1)

def policy(table,mode,budget,seed):
    r=np.random.default_rng(seed+100)
    q=np.full(N,.5); b=np.full(N,budget); counts=np.zeros((N,4),int)
    if mode!='passive':
        for _ in range(budget):
            j=np.where((b>0)&(np.maximum(q,1-q)<.94))[0]
            if not len(j): break
            a=choose(q[j],b[j],mode,r)
            z=table[j,a,counts[j,a]]
            counts[j,a]+=1
            b[j]-=C[a]
            likelihood=np.where(z[:,None],P[a],1-P[a])
            pos=q[j]*likelihood[:,1]
            q[j]=pos/(pos+(1-q[j])*likelihood[:,0])
    assert np.all(counts@C==budget-b) and b.min()>=0
    return q,counts

def run(seed):
    r=np.random.default_rng(seed)
    y=r.permutation(np.arange(N)%2)
    u=r.random((N,4,6))
    table=u<P[:,y].T[:,:,None]
    tie=r.integers(2,size=N)
    rows={}
    for case in ['independent','shared_error','degraded']:
        t=table.copy()
        if case=='shared_error': t[:,2,:]=t[:,2,:1].copy()
        if case=='degraded': t[:,3,:]=u[:,3,:] < (.4+.2*y[:,None])
        for budget in [1,3,6]:
            for mode in ['passive','random','repeat','uncertain','gain']:
                q,c=policy(t,mode,budget,seed)
                answer=np.where(q==.5,tie,q>.5)
                high=np.maximum(q,1-q)>=.94
                rows[f'{case}/{budget}/{mode}']=[(answer==y).mean(),(c@C).mean(),
                  c.sum(1).mean(),((answer!=y)&high).mean(),((q-y)**2).mean(),*c.mean(0)]
                if mode in ['repeat','uncertain','passive']: assert np.all(q==.5)
    return rows
if __name__=='__main__':
    raw=[run(i) for i in range(5)]
    avg={k:np.mean([d[k] for d in raw],0).tolist() for k in raw[0]}
    for k,v in avg.items():
        if '/6/' in k or k.endswith('gain'): print(k,np.round(v,5))
    with open('native_cognition_159_results.json','w') as f:
        json.dump(dict(seeds=list(range(5)),n_per_seed=N,likelihood=P.tolist(),cost=C.tolist(),
          columns=['accuracy','cost','queries','confident_error_all','brier','repeat','noise','cheap','precise'],
          mean=avg,raw=raw),f,indent=2)
