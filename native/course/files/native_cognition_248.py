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
def block(seed,mode):
    r=np.random.default_rng(seed);n=64;i=np.arange(n)
    z=r.normal(0,.75,(n,4));g=z
    for _ in range(3):g=env(g)[i,r.integers(12,size=n)]
    sigma,risk,freshness=[np.full(n,v) for v in mode]
    reverse=r.random(n)<risk
    good=r.random(n)<freshness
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
    return Y.astype(float)

# Each stream has six 192-task phases. Learner sees only selected reward.
modes=[(.02,.02,.15),(.4,.02,.95),(.4,.48,.15)]
def stream(s):
    rng=np.random.default_rng(238+s)
    while True:
        order=rng.permutation([0,1,2]*2)
        if np.all(np.diff(order)):break
    return np.vstack([block(238000+s*100+j,modes[k]) for j,k in enumerate(order.repeat(3))])

def data():
    y=np.stack([stream(i) for i in range(16)])
    clean=np.stack([np.vstack([block(640000+20*i+j,(.02,.02,.95)) for j in range(18)]) for i in range(16)])
    return dict(ordered=y,clean=clean)

def worlds(data):
    clean=data['clean'][:,:,:5]
    bad=clean.copy()
    fault=np.full(clean.shape[:2],-1)
    for i in range(len(clean)):
        for b in [1,3,5]:
            col=(3*i+b//2)%5
            sl=slice(192*b,192*(b+1))
            bad[i,sl,col]=0
            fault[i,sl]=col
    return dict(ordered=data['ordered'][:,:,:5],clean=clean,fault=bad),fault

# All attempts start at the same initial state. A hit ends the task.
# The simulation precomputes outcomes. Only the executed prefix is observed.
def run(train,test):
    trainsets,_=worlds(train)
    sets,_=worlds(test)
    rng=np.random.default_rng(246)
    shuffled=sets['ordered'].copy()
    for row in shuffled:rng.shuffle(row)
    sets['shuffled']=shuffled
    c=.06+cost[:5]
    x=np.vstack([y.reshape(-1,5) for y in trainsets.values()])
    # Offline training logs are randomized pairs, second observed on failure only.
    a=rng.integers(5,size=len(x));b=(a+rng.integers(1,5,size=len(x)))%5
    ii=np.arange(len(x))
    fail=x[ii,a]==0
    prior=np.bincount(a,weights=x[ii,a])/np.bincount(a)
    idx=(a*5+b)[fail]
    counts=np.bincount(idx,minlength=25).reshape(5,5)
    wins=np.bincount(idx,weights=x[ii[fail],b[fail]],minlength=25).reshape(5,5)
    cond=(wins+1)/(counts+2)
    np.fill_diagonal(cond,0)
    gain=prior[:,None]+(1-prior[:,None])*cond-c[:,None]-c
    np.fill_diagonal(gain,-np.inf)
    fixed=np.unravel_index(gain.argmax(),gain.shape)
    checkpoint=dict(prior=prior,conditional=cond,counts=counts,fees=c,fixed=fixed)
    from itertools import product
    # Optimize within the same finite policy family. Full outcomes for offline scoring only.
    grid=np.array(list(product([.90,.97,.995,1.],[0.,.1,.35],[0.,.06,.18])))
    def roll(y,params):
        D=len(params)
        n,t,k=y.shape
        decay,exp,threshold=params.T
        decay=decay[:,None,None]
        ids=np.arange(D)[:,None];rows=np.arange(n)[None,:]
        w=np.zeros((D,n,k));N=w.copy()
        hist=np.empty((D,n,t,8))
        def entropy(p):
            p=np.clip(p,1e-10,1-1e-10)
            return -p*np.log(p)-(1-p)*np.log(1-p)
        for j in range(t):
            p=(w+4*prior)/(N+4)
            a=(p-c+exp[:,None,None]/np.sqrt(1+N)).argmax(2)
            outcome=y[:,j]
            r=outcome[rows,a]
            q=cond[a]-c
            q[ids,rows,a]=-np.inf
            b=q.argmax(2)
            retry=(r==0)&(q.max(2)>threshold[:,None])
            h=r+retry*outcome[rows,b]
            fee=c[a]+retry*c[b]
            # Binary predictive entropy reduction after one sample with effective count N+4.
            m=p[ids,rows,a];s=N[ids,rows,a]+4
            info=entropy(m)-m*entropy((s*m+1)/(s+1))-(1-m)*entropy(s*m/(s+1))
            hist[:,:,j]=np.stack([h-fee,r-c[a],((p-outcome)**2).mean(2),info,h,fee,1.+retry,((p>=.5)==outcome).mean(2)],2)
            w*=decay;N*=decay
            w[ids,rows,a]+=r;N[ids,rows,a]+=1
            ix,iy=np.where(retry)
            addr=(ix,iy,b[ix,iy])
            w[addr]+=h[ix,iy];N[addr]+=1
        # Replay first 64 tasks without updates at stream end; fixed evaluation probe.
        probe=(w+4*prior)/(N+4)
        replay=((probe[:,:,None,:]-y[None,:,:64])**2).mean((1,2,3))
        return hist,replay
    def regret(y,h):
        # Worst phase shortfall versus best fixed ordered pair or single in that phase.
        def phase(v):return v.reshape(len(y),6,192).mean(2)
        best=np.maximum.reduce([phase(y[:,:,a]-c[a]+(1-y[:,:,a])*(y[:,:,b]-c[b] if b!=a else 0)) for a,b in product(range(5),repeat=2)])
        return np.maximum(0,best-h[:,:,:,0].reshape(len(h),len(y),6,192).mean(3)).max(2).mean(1)
    tr=np.concatenate(list(trainsets.values()))
    H,_=roll(tr,grid)
    u,first,err,info,*_=H.mean((1,2)).T
    risk=regret(tr,H)
    scores=np.stack([-err,first,u,-risk,info,u-err-.3*risk],1)
    labels=['prediction','first','return','regret','information','joint']
    # Break ties on overall return.
    choices=[np.lexsort((u,s))[-1] for s in scores.T]
    np.savez('native_cognition_248_weights.npz',grid=grid,training_scores=scores,chosen=choices,labels=labels,**checkpoint)
    assert np.isfinite(scores).all()
    labels+=["prediction_lower_threshold","return_higher_threshold"]
    for src,dst in [(0,2),(2,0)]:
        params=grid[choices[src]].copy();params[2]=grid[choices[dst],2]
        choices.append(int(np.flatnonzero((grid==params).all(1))[0]))
    result=dict(selected={l:grid[j].tolist() for l,j in zip(labels,choices)},sets={})
    print(result)
    for name,y in sets.items():
        h,probe=roll(y,grid[choices])
        risk=regret(y,h)
        table=result['sets'][name]={}
        for i,l in enumerate(labels):
            a=h[i].mean((0,1));v=h[i,:,:,0].mean(1)
            d=v-h[0,:,:,0].mean(1)
            phase=h[i,:,:,0].reshape(len(y),6,192)[:,1:]
            table[l]=dict(zip(['utility','first','brier','entropy_reduction','hit','fee','calls','accuracy'],a))
            table[l].update(early=phase[:,:,:32].mean(),late=phase[:,:,-32:].mean(),replay_brier=probe[i],worst_regret=risk[i],streams=v.tolist(),delta=d.mean(),paired_se=d.std(ddof=1)/4)
            assert np.allclose(a[0],a[4]-a[5])
        print(name,np.round(h.mean((1,2))[:,[0,2,4,6]],4))
    with open('native_cognition_248_results.json','w') as f:json.dump(result,f,indent=2)
if __name__=='__main__':
    train=data()
    test=dict(ordered=np.stack([stream(i) for i in range(100,116)]),clean=np.stack([np.vstack([block(740000+20*i+j,(.02,.02,.95)) for j in range(18)]) for i in range(16)]))
    run(train,test)
