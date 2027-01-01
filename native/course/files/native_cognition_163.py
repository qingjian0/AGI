"""NumPy + SciPy. Labels only used for simulation and final scoring."""
import numpy as np,json
from scipy.cluster.hierarchy import linkage,cut_tree
from scipy.sparse.csgraph import connected_components
def data(r,g,p,e,t=128):
    y=r.choice([-1.,1.],(t,1))
    roots=y*np.where(r.random((t,max(g)+1))<p,1,-1)
    return roots[:,g]*np.where(r.random((t,len(g)))<e,-1,1)
def features(x):
    i,j=np.triu_indices(x.shape[1],1)
    c=x.T@x/len(x)
    z=x-x.mean(1,keepdims=True)
    v=z.T@z/len(x)
    a,b=c.mean(0)[i],c.mean(0)[j]
    return np.stack([c[i,j],v[i,j],a+b,abs(a-b),np.full(len(i),c.mean())],1)
def train(seed,mixed=False):
    r=np.random.default_rng(seed)
    samples=[]
    for it in range(320):
        k=r.choice([4,6,8])
        g=r.permutation(np.arange(24)%k)
        if mixed and it%2: g=r.permutation(np.r_[np.arange(k),r.choice(k,24-k,p=r.dirichlet(np.ones(k)*.45))])
        x=data(r,g,r.uniform(.65,.92),r.uniform(.03,.18),256)
        samples.append((features(x[:128]),features(x[128:])[:,1]))
    X,Y=map(np.concatenate,zip(*samples))
    w=r.normal(size=(5,16)); b=np.zeros(16); v=r.normal(0,.1,16)
    params=[w,b,v];m=[0]*3;u=[0]*3
    for t in range(1,1001):
        idx=r.integers(len(X),size=256);x=X[idx]
        h=np.tanh(x@w+b);d=(h@v-Y[idx])/len(idx);dh=d[:,None]*v*(1-h*h)
        for l,grad in enumerate([x.T@dh,dh.sum(0),h.T@d]):
            m[l]=.9*m[l]+.1*grad;u[l]=.999*u[l]+.001*grad**2
            params[l]-=.005*m[l]/(1-.9**t)/(np.sqrt(u[l]/(1-.999**t))+1e-8)
    return lambda x:np.tanh(x@w+b)@v
def gap(s):
    tree=linkage(s.max()-s,method='average')
    k=len(tree)-np.argmax(np.diff(tree[:,2]))
    return cut_tree(tree,n_clusters=[k]).ravel()
def score(g,h):
    i,j=np.triu_indices(len(g),1)
    a=g[i]==g[j];b=h[i]==h[j]
    return [2*(a&b).sum()/max(1,a.sum()+b.sum()),len(set(h)),float(np.array_equal(a,b))]
def select(x):
    # Rank nested partitions by two-level covariance fit plus group cost.
    n=x.shape[1];i,j=np.triu_indices(n,1)
    a=(x.T@x/len(x))[i,j]
    tree=linkage(a.max()-a,method='average')
    h=np.arange(n);hs=[h.copy()]
    for t,(l,r,_,_) in enumerate(tree):
        h[(h==l)|(h==r)]=n+t;hs.append(h.copy())
    hs=np.array(hs)
    same=hs[:,i]==hs[:,j]
    count=same.sum(1);s=same@a
    hi=s/count.clip(1);lo=(a.sum()-s)/(len(a)-count).clip(1)
    loss=-(hi*s+lo*(a.sum()-s))
    return [hs[np.argmin(loss+c*np.arange(n,0,-1)*np.log(n)/len(x))] for c in [0,1]]
def edges(h):
    return h[:,None]==h[None,:]
def guarded(x,h):
    rng=np.random.default_rng(177)
    def var(z):
        m=z.T@z/len(z)
        return m[np.triu_indices(len(m),1)].var()
    null=max(var(rng.permuted(x,axis=1)) for _ in range(19))
    return h if var(x)>null else np.zeros(len(h),int)
def adaptive(x,structured=False):
    # Choose window using a disjoint recent validation block, then refit.
    past=x[:-32]; val=features(x[-32:])[:,0]
    recent=features(past[-64:])[:,0]; old=features(past)[:,0]
    if structured:
        def predict(z,a):
            mask=edges(select(z)[1])[np.triu_indices(z.shape[1],1)]
            return np.where(mask,a[mask].mean() if mask.any() else 0,a[~mask].mean() if (~mask).any() else 0)
        recent=predict(past[-64:],recent)
        old=predict(past,old)
    short=((recent-val)**2).mean()<((old-val)**2).mean()
    return select(x[-96:] if short else x)[1],short
def run(seed):
    old=train(seed);mix=train(seed,True);r=np.random.default_rng(700+seed)
    out={}
    for name,n,k,p,e in [('base',24,6,.8,.1),('more',48,12,.8,.1),('noise',48,12,.8,.26),
                         ('reliable',24,6,.97,.04),('unequal',32,5,.85,.15),('single',24,1,.8,.1),('long_noise',48,12,.8,.26)]:
        rows=[]
        for _ in range(30):
            g=r.permutation(np.repeat(range(5),[20,5,3,2,2]) if name=='unequal' else np.arange(n)%k)
            x=data(r,g,p,e,1024 if name=="long_noise" else 128)
            f=features(x)
            fits=select(x)
            rows.append([score(g,h) for h in [gap(old(f)),gap(mix(f)),gap(f[:,0]),*fits,guarded(x,fits[1])]])
        out[name]=np.mean(rows,0).tolist()
    # Independent follow-up streams. Wait for two successive matching estimates.
    for label,n,k,p,e in [('unequal',32,5,.85,.15),('noise',48,12,.8,.26)]:
        rows=[]
        for _ in range(30):
            g=r.permutation(np.repeat(range(5),[20,5,3,2,2]) if k==5 else np.arange(n)%k)
            x=data(r,g,p,e,1024)
            h=select(x[:128])[1];first=score(g,h)[2]
            for t in (256,512,1024):
                new=select(x[:t])[1];ok=np.array_equal(edges(h),edges(new));h=new
                if ok:break
            rows.append([first,ok,ok*score(g,h)[2],t,score(g,select(x)[1])[2]])
        out['wait_'+label]=np.mean(rows,0).tolist()
    d=[]
    for _ in range(30):
        # Genuine split and merge with persistent channels
        g=r.permutation(np.arange(24)%8)
        gs=[g//2,g,g//2]
        x=np.concatenate([data(r,z,.8,.12,192) for z in gs])
        row=[]
        for t in (224,256,288,384,416,448,480,576):
            a,short=adaptive(x[:t])
            alt,_=adaptive(x[:t],True)
            row.append([score(gs[(t-1)//192],h)[2] for h in [select(x[:t])[1],select(x[t-96:t])[1],a,alt]]+[short])
        d.append(row)
    out['dynamic']=np.mean(d,0).tolist()
    return out
if __name__=='__main__':
    raw=[run(i) for i in range(5)]
    avg={k:np.mean([d[k] for d in raw],0).tolist() for k in raw[0]}
    for k,v in avg.items(): print(k,np.round(v,4))
    with open('native_cognition_163_results.json','w') as f:
        json.dump(dict(seeds=list(range(5)),worlds_per_seed=30,methods=['net','mixed_net','raw_gap','fit','penalty','guarded_penalty'],
          columns=['pair_f1','groups','exact'],wait=['first_exact','coverage','accepted_and_exact','mean_steps','full_exact'],
          dynamic=['full_exact','recent_exact','adaptive_exact','structured_exact','fraction_recent'],elapsed=[32,64,96,192]*2,mean=avg,raw=raw),f,indent=2)
