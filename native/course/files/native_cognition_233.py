"""NumPy CPU. Labels only for frozen probes. Row-major minibatches."""
import os,json
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
def gen(seed,alt=False):
    r=np.random.default_rng(seed+23200)
    M=r.normal(0,.5,(4,128));N=r.normal(0,.14,(12,128))
    U=r.normal(0,.16,(6,4));V=r.normal(0,.25,(6,4))
    def sample(n,k,joint=False):
        z=r.normal(size=(n,4))
        def obs(z):return np.tanh(z@M+r.normal(size=(n,12))@N)+r.normal(0,.06,(n,128))
        X=[obs(z)];Z=[z];actions=[]
        for _ in range(k):
            ids=r.random((n,6)).argsort(1)[:,:1+int(joint)]
            a=(np.eye(6)[ids]*r.choice([-1,1],(*ids.shape,1))).sum(1)
            z=.97*z+a@U+(a@V)*(np.sin(1.5*np.roll(z,1,axis=1)) if alt else np.tanh(np.roll(z,1,axis=1)))
            actions.append(a);X.append(obs(z));Z.append(z)
        return np.array(X),np.array(actions),np.array(Z)
    return sample
def init(seed):
    r=np.random.default_rng(seed)
    return [r.normal(0,s,shape) for s,shape in [(.075,(128,8)),(.08,(8,128)),(.05,(6,8)),(.03,(6,64))]]
def step(h,a,P,mode):
    G=(a@P[3]).reshape(-1,8,8) if mode=='gated' else np.zeros((len(h),8,8))
    return .97*h+a@P[2]+(np.tanh(h)[:,None,:]@G)[:,0],G
def loss(P,X,A,mode):
    H=[X[0]@P[0]];Gs=[]
    for a in A:
        h,g=step(H[-1],a,P,mode);H.append(h);Gs.append(g)
    h=np.array(H[1:]);p=h@P[1]
    y=np.tanh(p) if mode!='linear' else p
    e=y-X[1:];d=e/e.size
    if mode!='linear':d*=1-y*y
    grad=[np.zeros_like(v) for v in P]
    grad[1]=h.reshape(-1,8).T@d.reshape(-1,128)
    dh=d@P[1].T;back=np.zeros_like(H[0])
    for i in reversed(range(len(A))):
        back+=dh[i];u=np.tanh(H[i])
        grad[2]+=A[i].T@back
        if mode=='gated':grad[3]+=A[i].T@(u[:,:,None]*back[:,None,:]).reshape(-1,64)
        back=.97*back+(1-u*u)*(Gs[i]@back[:,:,None])[:,:,0]
    grad[0]=X[0].T@back
    return .5*np.mean(e*e),grad
def check():
    X,A,_=gen(88)(12,3);P=init(0)
    for p,d in zip(P,loss(P,X,A,'gated')[1]):
        j=np.unravel_index(abs(d).argmax(),d.shape)
        eps=1e-5;p[j]+=eps;hi=loss(P,X,A,'gated')[0];p[j]-=2*eps;lo=loss(P,X,A,'gated')[0];p[j]+=eps
        assert abs((hi-lo)/(2*eps)-d[j])<1e-7
def score(z,t):return float(1-((z-t)**2).sum()/((t-t.mean(0))**2).sum())
def run(seed):
    alt=seed>=12;seed%=12
    sample=gen(seed,alt)
    X,A,_=sample(6144,3)
    Xp,_,Zp=sample(512,0)
    Xt,At,Zt=sample(1024,12,True)
    result={}
    for mode in ["gated"]:
        P=init(seed);r=np.random.default_rng(32000+seed)
        m=[0]*4;v=[0]*4
        for t in range(1,901):
            b=r.integers(6144,size=96)
            for j,d in enumerate(loss(P,X[:,b],A[:,b],mode)[1]):
                m[j]=.9*m[j]+.1*d;v[j]=.999*v[j]+.001*d*d
                P[j]-=(.004 if t<750 else .001)*m[j]/(1-.9**t)/(np.sqrt(v[j]/(1-.999**t))+1e-8)
    H=Xp[0]@P[0];T=Xt[0]@P[0]
    probe=np.linalg.lstsq(H,Zp[0],rcond=None)[0]
    _,s,R=np.linalg.svd(H,full_matrices=False)
    def roll(h,d=8):
        proj=R[:d].T@R[:d]
        h=h@proj
        for a in At:h=step(h,a,P,'gated')[0]@proj
        return score(h@probe,Zt[-1])
    result['d95']=int(np.searchsorted(np.cumsum(s*s)/sum(s*s),.95)+1)
    result['d99']=int(np.searchsorted(np.cumsum(s*s)/sum(s*s),.99)+1)
    import itertools
    # Choose one-to-one assignments and signs on calibration samples only.
    def match(h,t):
        corr=np.corrcoef(h.T,Zp[0].T)[:4,4:]
        perm=max(itertools.permutations(range(4)),key=lambda p:abs(corr[np.arange(4),p]).sum())
        a=np.sum(h*Zp[0][:,perm],0)/np.sum(h*h,0)
        return score(t*a,Zt[0][:,perm])
    result['axis_r2']=match(H@R[:4].T,T@R[:4].T)
    result['joint_r2']=score(T@R[:4].T@np.linalg.lstsq(H@R[:4].T,Zp[0],rcond=None)[0],Zt[0])
    result['roll']=[roll(T,d) for d in range(1,9)]
    # New sensors, same physical system. Fit map on synchronized observations only.
    r=np.random.default_rng(23300+seed)
    M=r.normal(0,.5,(4,128));N=r.normal(0,.14,(12,128))
    def obs(z):return np.tanh(z@M+r.normal(size=(len(z),12))@N)+r.normal(0,.06,(len(z),128))
    new=obs(Zt[0])
    source,_,latent=sample(1024,0)
    Xnew=obs(latent[0]);ref=source[0]@P[0]
    result['unaligned']=roll(new@P[0])
    result['paired']=[]
    for n in [16,64,256,1024]:
        def align(target):return np.linalg.solve(Xnew[:n].T@Xnew[:n]+n*.05*np.eye(128),Xnew[:n].T@target[:n])
        E=align(ref)
        result['paired'].append(roll(new@E))
    result['shuffled']=roll(new@align(np.roll(ref,1,0)))
    def quad(h):
        i,j=np.triu_indices(8)
        return np.c_[h,h[:,i]*h[:,j],np.ones(len(h))]
    def concept(z):return z[:,0]*z[:,1]-z[:,2]*z[:,3]
    label=concept(Zp[0]);truth=concept(Zt[0])
    linear=np.linalg.lstsq(np.c_[H,np.ones(len(H))],label,rcond=None)[0]
    q=np.linalg.lstsq(quad(H),label,rcond=None)[0]
    result['concept']=[score(np.c_[T,np.ones(len(T))]@linear,truth),score(quad(T)@q,truth),score(quad(new@E)@q,truth)]
    # Reach a new target using one of twelve signed actions. Simulator for grading only.
    r0=np.random.default_rng(seed+23200)
    r0.normal(size=(16,128));U=r0.normal(0,.16,(6,4));V=r0.normal(0,.25,(6,4))
    z=Zt[0];g=r.normal(size=z.shape);actions=np.r_[np.eye(6),-np.eye(6)]
    def physics(a):
        v=np.roll(z,1,axis=1)
        return .97*z+a@U+(a@V)*(np.sin(1.5*v) if alt else np.tanh(v))
    assert np.allclose(physics(At[0]),Zt[1])
    def dist(a):return ((a-g)**2).sum(1)
    costs=np.stack([dist(physics(a)) for a in actions])
    def plan(h):
        estimates=np.stack([dist(step(h,np.broadcast_to(a,(len(h),6)),P,'gated')[0]@probe) for a in actions])
        i=estimates.argmin(0)
        return [float((i==costs.argmin(0)).mean()),float(costs[i,np.arange(len(i))].mean())]
    result['plan']=[plan(T),plan(new@E),plan(np.roll(T,1,0))]
    result['random_best']=[float(costs.mean()),float(costs.min(0).mean())]
    if seed==0 and not alt:np.savez_compressed('native_cognition_233_model.npz',encoder=P[0],decoder=P[1],action=P[2],gate=P[3],probe=probe,components=R,adapter=E,quadratic=q)
    return result
if __name__=='__main__':
    from multiprocessing import Pool
    check()
    with Pool(6) as pool:rows=pool.map(run,range(24))
    out={}
    for label,group in [('tanh',rows[:12]),('sine',rows[12:])]:
        means={k:np.mean([row[k] for row in group],0).tolist() for k in group[0]}
        print(label,means)
        out[label]=dict(mean=means,raw=group)
    json.dump(out,open('native_cognition_233_results.json','w'),indent=2)
