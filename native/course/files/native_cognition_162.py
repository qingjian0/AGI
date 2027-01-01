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
def train(seed):
    r=np.random.default_rng(seed)
    samples=[]
    for _ in range(320):
        k=r.choice([4,6,8])
        g=r.permutation(np.arange(24)%k)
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
def methods(x,net):
    f=features(x)
    fixed=connected_components(x.T@x/len(x)>.5,directed=False)[1]
    # Two latent Gaussian components for pair scores; equal variance.
    a=f[:,0];mu=np.array([a.min(),a.max()]);var=a.var()+1e-6;prior=np.ones(2)/2
    for _ in range(25):
        log=np.log(prior+1e-10)-(a[:,None]-mu)**2/(2*var)
        z=np.exp(log-log.max(1,keepdims=True));z/=z.sum(1,keepdims=True)
        prior=z.mean(0);mu=(a@z)/(z.sum(0)+1e-10)
        var=(z*(a[:,None]-mu)**2).sum()/len(a)+1e-6
    adj=np.eye(x.shape[1]);adj[np.triu_indices(len(adj),1)]=z[:,1]>z[:,0]
    # Exchangeable null: shuffle channels within each row, preserving row totals.
    rng=np.random.default_rng(177)
    def variance(z):
        mat=z.T@z/len(z)
        return mat[np.triu_indices(len(mat),1)].var()
    null=max(variance(rng.permuted(x,axis=1)) for _ in range(19))
    guarded=gap(a) if variance(x)>null else np.zeros(x.shape[1])
    return [fixed,connected_components(adj,directed=False)[1],gap(a),gap(f[:,1]),gap(net(f)),guarded]
def score(g,h):
    i,j=np.triu_indices(len(g),1)
    a=g[i]==g[j];b=h[i]==h[j]
    return [2*(a&b).sum()/max(1,a.sum()+b.sum()),len(set(h)),float(np.array_equal(a,b))]
def run(seed):
    net=train(seed);r=np.random.default_rng(700+seed)
    out={}
    for name,n,k,p,e in [('base',24,6,.8,.1),('more',48,12,.8,.1),('noise',48,12,.8,.26),
                         ('reliable',24,6,.97,.04),('unequal',32,5,.85,.15),('single',24,1,.8,.1),('long_noise',48,12,.8,.26)]:
        rows=[]
        for _ in range(30):
            g=r.permutation(np.repeat(range(5),[20,5,3,2,2]) if name=='unequal' else np.arange(n)%k)
            x=data(r,g,p,e,1024 if name=="long_noise" else 128)
            rows.append([score(g,h) for h in methods(x,net)])
        out[name]=np.mean(rows,0).tolist()
    # Reassign 24 channels from four groups to eight and back. No change flag.
    rows=[]
    for _ in range(30):
        gs=[r.permutation(np.arange(24)%k) for k in (4,8,4)]
        stream=np.concatenate([data(r,g,.8,.12) for g in gs])
        rows.append([[score(gs[t//128],gap(net(features(stream[t-128:t])))),
                      score(gs[t//128],gap(net(features(stream[:t]))))] for t in (160,192,224,255,288,320,352,383)])
    out['dynamic']=np.mean(rows,0).tolist()
    return out
if __name__=='__main__':
    raw=[run(i) for i in range(5)]
    avg={k:np.mean([d[k] for d in raw],0).tolist() for k in raw[0]}
    for k,v in avg.items(): print(k,np.round(v,4))
    with open('native_cognition_162_results.json','w') as f:
        json.dump(dict(seeds=list(range(5)),worlds_per_seed=30,methods=['fixed','mixture','raw_gap','center_gap','net_gap','guarded_raw'],
             columns=['pair_f1','estimated_groups','exact_partition'],dynamic_methods=['rolling','all_history'],
             dynamic_elapsed=[32,64,96,127]*2,mean=avg,raw=raw),f,indent=2)
