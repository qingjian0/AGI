"""NumPy. Requires native_cognition_233_model.npz. Frozen seed-0 Tanh world."""
import os,json
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
r=np.random.default_rng(23200)
M=r.normal(0,.5,(4,128));N=r.normal(0,.14,(12,128))
U=r.normal(0,.16,(6,4));V=r.normal(0,.25,(6,4))
A=np.r_[np.eye(6),-np.eye(6)]
U=A@U;V=A@V
P=np.load('native_cognition_233_model.npz')
E=P['encoder'];D=P['probe'];B=A@P['action'];G=(A@P['gate']).reshape(12,8,8)
radius=.18
def env(z):
    return .97*z[...,None,:]+U+V*np.tanh(np.roll(z,1,axis=-1))[...,None,:]
def dist(z,g):return np.linalg.norm(z-g,axis=-1)
def advance(h):
    return .97*h[...,None,:]+B+np.einsum('...i,aij->...aj',np.tanh(h),G)
def feat(h,g,t):
    return np.c_[h@D,2*(g-h@D),np.full(len(h),t-2.5)]
def net(x,p):
    W,b,V,c,L,d=p
    a=np.maximum(x@W+b,0);h=np.maximum(a@V+c,0)
    return a,h,h@L+d
def sense(z,i):
    r=np.random.default_rng(234+i)
    noise=r.normal(size=(3,len(z),12))@N;sensor=r.normal(0,.06,(3,len(z),128))
    return (np.tanh(z@M+noise[0])+sensor[0])@E
# Also requires native_cognition_235_weights.npz and native_cognition_234_results.json.
w=np.load('native_cognition_235_weights.npz')
models=[[w[f'p{i}_{j}'] for j in range(6)] for i in range(3,6)]
def planner(z,g,offset):
    h=sense(z,offset);i=np.arange(len(z))
    q=np.stack([net(feat(h,g,3),p)[2] for p in models])
    order=q.mean(0).argsort(1)
    val=np.sort(q.mean(0),axis=1)
    spread=q.std(0).mean(1)
    # Sensitivity of one-step predictions to latent state perturbations.
    eps=.15*np.eye(4)@np.linalg.pinv(D)
    sensitivity=np.linalg.norm((advance(h[:,None]+eps)-advance(h)[:,None])@D,axis=-1).std((1,2))
    end=advance(advance(advance(h)))@D
    errors=dist(end,g[:,None,None,None]).reshape(len(z),12,144)[i[:,None],order]
    features=[];hits=[]
    for width in (1,4,12):
        e=errors[:,:width].reshape(len(z),-1)
        j=e.argmin(1);first=order[i,j//144]
        s=z
        for a in [first,j//12%12,j%12]:s=env(s)[i,a]
        hits.append(dist(s,g)<=radius)
        if width<12:
            best=e[i,j]
            features.append(np.c_[best, best**2,spread,sensitivity,val[:,0],val[:,width],val[:,width]-val[:,0],best-val[:,width],dist(h@D,g),np.linalg.norm(h,axis=1),np.sort(e,1)[:,1]-best])
    return np.stack(features,1),np.stack(hits,1).astype(float)
def collect(z,g,offset):
    return [np.vstack(col) for col in zip(*(planner(z[i:i+48],g[i:i+48],offset+i) for i in range(0,len(z),48)))]
def generate(n,seed,scale):
    rng=np.random.default_rng(seed);z=rng.normal(0,scale,(n,4));g=z
    for j in range(3):g=env(g)[np.arange(n),rng.integers(12,size=n)]
    return collect(z,g,seed)
def design(X):
    a,b=np.triu_indices(X.shape[1])
    return np.c_[np.ones(len(X)),X,X[:,a]*X[:,b]]
def fit(x,y):
    mu=x.mean(0);sd=x.std(0)+1e-8
    Z=design((x-mu)/sd)
    return mu,sd,np.linalg.solve(Z.T@Z+30*np.eye(Z.shape[1]),Z.T@y)
def predict(x,m):
    mu,sd,b=m
    return design((x-mu)/sd)@b
def evaluate(x,y):
    n=len(y);i=np.arange(n);rows={}
    mid,deep=(96,39) if n==200 else (n//2,3*n//16)
    def record(k,r):
        idx=np.zeros(n,int)
        a=np.argsort(-r[:,0])[:mid]
        idx[a]=1;idx[a[np.argsort(-r[a,1])[:deep]]]=2
        rows[k]=y[i,idx]
        assert np.mean(np.array([168,636,1884])[idx])==636
    record('disagreement',x[:,:,2])
    record('sensitivity',x[:,:,3])
    record('remaining_distance',x[:,:,0])
    record('gain',np.stack([predict(x[:,k],gains[k]) for k in range(2)],1))
    record('failure',np.stack([predict(x[:,k],fails[k]) for k in range(2)],1))
    rows['matched_random']=y@np.array([1-mid/n,(mid-deep)/n,deep/n])
    rows.update(shallow=y[:,0],fixed4=y[:,1],full=y[:,2])
    idx=(predict(x[:,0],gains[0])>=cut0).astype(int)
    idx[idx==1]+=predict(x[idx==1,1],gains[1])>=cut1
    rows['solo']=y[i,idx]
    rows['solo_budget']=np.array([168,636,1884])[idx]
    print(n,{k:round(v.mean(),4) for k,v in rows.items()})
    return {k:v.tolist() for k,v in rows.items()}
if __name__=='__main__':
    X,Y=generate(6144,90000,.75)
    gains=[fit(X[:,i],Y[:,2]-Y[:,i]) for i in range(2)]
    fails=[fit(X[:,i],1-Y[:,i]) for i in range(2)]
    cut0=np.median(predict(X[:,0],gains[0]))
    cut1=np.quantile(predict(X[predict(X[:,0],gains[0])>=cut0,1],gains[1]),.625)
    old=json.load(open('native_cognition_234_results.json'))
    x,y=collect(np.array(old['z']),np.array(old['goal']),0)
    assert np.array_equal(y[:,2],np.array(old['raw']['open'])[:,0])
    results=dict(ordinary=evaluate(x[:1024],y[:1024]),hard=evaluate(x[1024:],y[1024:]),fresh=evaluate(*generate(2048,110000,.75)),shift=evaluate(*generate(2048,120000,1.25)))
    json.dump(dict(cuts=[cut0,cut1],scores=results,weights={name:[[a.tolist() for a in m] for m in ms] for name,ms in [('gain',gains),('failure',fails)]}),open('native_cognition_236_results.json','w'))
