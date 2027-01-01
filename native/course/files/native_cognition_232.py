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
    for mode in ['linear','additive','gated']:
        P=init(seed);r=np.random.default_rng(32000+seed)
        m=[0]*4;v=[0]*4
        for t in range(1,901):
            b=r.integers(6144,size=96)
            for j,d in enumerate(loss(P,X[:,b],A[:,b],mode)[1]):
                m[j]=.9*m[j]+.1*d;v[j]=.999*v[j]+.001*d*d
                P[j]-=(.004 if t<750 else .001)*m[j]/(1-.9**t)/(np.sqrt(v[j]/(1-.999**t))+1e-8)
        probe=np.linalg.lstsq(Xp[0]@P[0],Zp[0],rcond=None)[0]
        if seed==0 and not alt:np.savez_compressed('native_cognition_232_'+mode+'.npz',encoder=P[0],decoder=P[1],action=P[2],gate=P[3],probe=probe)
        h0=Xt[0]@P[0]
        row=[score(h0@probe,Zt[0])]
        for h,actions in [(h0,At),(np.zeros_like(h0),At),(h0,np.zeros_like(At)),(np.roll(h0,1,0),At)]:
            for i,a in enumerate(actions):
                h,_=step(h,a,P,mode)
                if i in [0,2,11]:row.append(score(h@probe,Zt[i+1]))
        result[mode]=row
    return result
if __name__=='__main__':
    from multiprocessing import Pool
    check()
    with Pool(6) as pool:raw=pool.map(run,range(24))
    extra=raw[12:];raw=raw[:12]
    for m in extra[0]:print("sin",m,np.round(np.mean([a[m] for a in extra],0),4))
    mean={m:np.mean([a[m] for a in raw],0).tolist() for m in raw[0]}
    for m,v in mean.items():print(m,np.round(v,4))
    json.dump(dict(columns=['initial']+[f'{k}_{i}' for k in ['full','zero_initial','zero_actions','swapped_initial'] for i in [1,3,12]],mean=mean,raw=raw,sine=extra),open('native_cognition_232_results.json','w'),indent=2)
