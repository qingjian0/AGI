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
# Also requires native_cognition_235_weights.npz. All interventions simulated.
w=np.load('native_cognition_235_weights.npz')
models=[[w[f'p{i}_{j}'] for j in range(6)] for i in range(3,6)]
names=['act','think','observe','recall','experiment','help']
cost=np.array([0,.045,.055,.025,.065,.30])
def block(seed,shift=False):
    r=np.random.default_rng(seed);n=64;i=np.arange(n)
    z=r.normal(0,.75,(n,4));g=z
    for _ in range(3):g=env(g)[i,r.integers(12,size=n)]
    # No regime label is supplied. Diagnostic signals are available before choosing.
    sigma=r.choice([.02,.14,.40],n)
    risk=r.choice([.02,.48],n)
    freshness=r.choice([.15,.95],n)
    reverse=r.random(n)<risk
    good=r.random(n)<(1-freshness if shift else freshness)
    def sense(state,sd):
        return (np.tanh(state@M+r.normal(size=(n,12))@N)+r.normal(size=(n,128))*.06)@E+r.normal(size=(n,4))*np.asarray(sd).reshape(-1,1)@np.linalg.pinv(D)
    h=sense(z,sigma)
    archived=sense(np.where(good[:,None],z,r.normal(0,.75,z.shape)),.02)
    def plan(state,deep=False):
        q=np.stack([net(feat(state,g,3),p)[2] for p in models])
        order=q.mean(0).argsort(1)[:,:12 if deep else 1]
        H=advance(state)[i[:,None],order]
        err=dist(advance(advance(H))@D,g[:,None,None,None]).reshape(n,-1)
        j=err.argmin(1)
        v=np.sort(q.mean(0),1)
        features=np.c_[sigma,risk,freshness,err[i,j],v[:,0],v[:,1]-v[:,0],q.std(0).mean(1),dist(state@D,g),np.linalg.norm(state,axis=1)]
        return np.c_[order[i,j//144],j//12%12,j%12],features
    def hit(path,flip=False):
        s=z
        for a in path.T:s=env(s)[i,(a+6*(reverse^flip))%12]
        return dist(s,g)<=radius
    path,F=plan(h)
    # Independent resettable test rig: execute one signed command and measure response.
    idx=np.argmax(np.linalg.norm(U[:6],axis=1))
    signal=U[idx]*(1-2*reverse[:,None])+r.normal(0,.18,(n,4))
    flip=signal@U[idx]<0
    obs=(h+sense(z,sigma)+sense(z,sigma))/3
    helper=sum(sense(z,.01) for _ in range(4))/4
    Y=np.stack([hit(path),hit(plan(h,True)[0]),hit(plan(obs)[0]),hit(plan(archived)[0]),hit(path,flip),hit(plan(helper,True)[0],flip)],1)
    return F,Y.astype(float),np.c_[good,reverse]
def sample(start,count,shift=False):
    return [np.vstack(a) for a in zip(*(block(start+j,shift) for j in range(count)))]
def design(F,mu,sd):
    x=(F-mu)/sd;i,j=np.triu_indices(x.shape[1])
    return np.c_[np.ones(len(x)),x,x[:,i]*x[:,j]]
def fit(F,Y):
    mu=F.mean(0);sd=F.std(0);X=design(F,mu,sd)
    return mu,sd,np.linalg.solve(X.T@X+60*np.eye(X.shape[1]),X.T@Y)
def evaluate(F,Y,info,P):
    mu,sd,b=P
    est=design(F,mu,sd)@b
    i=np.arange(len(Y));U=Y-cost
    choice=(est-cost).argmax(1)
    def report(k):return np.array([Y[i,k].mean(),cost[k].mean(),U[i,k].mean()])
    rows={s:report(j).tolist() for j,s in enumerate(names)}
    rows['router']=report(choice).tolist();rows['no_fee']=report(est.argmax(1)).tolist()
    freq=np.bincount(choice,minlength=6)/len(i)
    rows['matched_random']=(freq@np.array([report(j) for j in range(6)])).tolist()
    rows['oracle']=report(U.argmax(1)).tolist()
    rows['no_help']=report((est[:,:5]-cost[:5]).argmax(1)).tolist()
    mu2,sd2,b2=blind
    est2=design(F[:,3:],mu2,sd2)@b2
    rows['no_diagnostics']=report((est2-cost).argmax(1)).tolist()
    rows['no_help_no_diagnostics']=report((est2[:,:5]-cost[:5]).argmax(1)).tolist()
    rows['no_recall']=report((est-cost-[0,0,0,10,0,0]).argmax(1)).tolist()
    baseline=U@freq
    delta=U[i,choice]-baseline
    ci=np.quantile(np.random.default_rng(237).choice(delta,(1500,len(i))).mean(1),[.025,.975])
    print(np.round(list(rows.values()),4),np.round(freq,3),ci)
    conditional={}
    for name,mask in [('clean',(F[:,0]==.02)&(F[:,1]==.02)),('poor',F[:,0]==.4),('risk',F[:,1]==.48)]:
        conditional[name]=(np.bincount(choice[mask],minlength=6)/mask.sum()).tolist()
    print(conditional)
    return dict(scores=rows,rates=freq.tolist(),by_condition=conditional,ci=ci.tolist(),choices=choice.tolist(),outcomes=Y.astype(int).tolist())
if __name__=='__main__':
    train=sample(237000,192)
    P=fit(*train[:2]);blind=fit(train[0][:,3:],train[1])
    out=dict(blind=[v.tolist() for v in blind],names=names,cost=cost.tolist(),metrics=['success','cost','net'],weights=[v.tolist() for v in P])
    for name,start,shift in [('test',238000,False),('stale',238000,True)]:
        print(name);out[name]=evaluate(*sample(start,64,shift),P)
    with open('native_cognition_237_results.json','w') as f:json.dump(out,f)
