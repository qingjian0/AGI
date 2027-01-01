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
    # Three estimates on the SAME observed actions: frozen, cumulative, fading.
    report={}
    for key,y in sets.items():
        n,t,k=y.shape
        i=np.arange(n)
        result=report[key]={}
        for policy in ['online','fixed','frozen','cumulative','blend','meta','local']:
            w=np.zeros((n,k));N=w.copy();W=w.copy();L=w.copy()
            s=np.zeros((n,k,k));T=s.copy();S=s.copy();U=s.copy()
            logw=np.zeros((n,3));local=np.zeros((n,k+1,3))
            def mixture(g):
                if policy in ('online','fixed','frozen','cumulative'):
                    return np.eye(3)[np.full(n,dict(online=2,fixed=0,frozen=0,cumulative=1)[policy])]
                if policy=='blend':return np.ones((n,3))/3
                z=local[i,g] if policy=='local' else logw
                z=np.exp(z-z.max(1,keepdims=True))
                return z/z.sum(1,keepdims=True)
            def learn(group,ix,p,r):
                # Pre-update predictions only. Discount old evidence gradually.
                loss=(p-r[:,None])**2
                logw[ix]=.985*logw[ix]-4*loss
                local[ix,group[ix]]=.985*local[ix,group[ix]]-4*loss
            history=[];group=np.zeros(n,int)
            for j in range(t):
                mix=mixture(group)
                probs=np.stack([np.broadcast_to(prior,w.shape),(W+4*prior)/(L+4),(w+4*prior)/(N+4)],2)
                explore=np.stack([np.zeros_like(w),.1/np.sqrt(1+L),.1/np.sqrt(1+N)],2)
                first=(((probs+explore)*mix[:,None,:]).sum(2)-c).argmax(1)
                if policy=='fixed':first=np.full(n,fixed[0])
                hit=y[i,j,first]
                learn(group,i,probs[i,first],hit)
                w*=.97;N*=.97
                w[i,first]+=hit;N[i,first]+=1
                W[i,first]+=hit;L[i,first]+=1
                s*=.98;T*=.98
                f=cond[first];u=U[i,first];v=T[i,first]
                estimates=np.stack([f,(S[i,first]+4*f)/(4+u),(s[i,first]+4*f)/(4+v)],2)
                bonus=np.stack([np.zeros_like(u),.1/np.sqrt(1+u),.1/np.sqrt(1+v)],2)
                q=((estimates+bonus)*mixture(first+1)[:,None,:]).sum(2)-c
                q[i,first]=-np.inf
                second=q.argmax(1)
                ok=(hit==0)&(q.max(1)>0)
                if policy=='fixed':second=np.full(n,fixed[1]);ok=hit==0
                ix=i[ok];b=second[ix]
                assert np.all(first[ix]!=b)
                r=y[ix,j,b]
                learn(first+1,ix,estimates[ix,b],r)
                address=(ix,first[ix],b)
                s[address]+=r;T[address]+=1;S[address]+=r;U[address]+=1
                success=hit.copy();success[ix]+=r
                fee=c[first]+ok*c[second]
                history.append(np.c_[success-fee,success,fee,1+ok,mix])
            if policy in ('meta','local'):
                for name,arr in dict(fast_hits=w,fast_counts=N,slow_hits=W,slow_counts=L,retry_fast_hits=s,retry_fast_counts=T,retry_slow_hits=S,retry_slow_counts=U,log_scores=logw if policy=='meta' else local).items():
                    checkpoint[key+'_'+policy+'_'+name]=arr.copy()
            h=np.stack(history,1);a=h.mean((0,1));v=h[:,:,0].mean(1)
            if policy=='online':base=v
            d=v-base
            row=result[policy]=dict(utility=a[0],hit=a[1],fee=a[2],calls=a[3],first_weights=a[4:].tolist(),streams=v.tolist(),delta=d.mean(),se=d.std(ddof=1)/np.sqrt(n))
            if key=='ordered':
                phases=h[:,:,0].reshape(n,6,192)[:,1:]
                row.update(early=phases[:,:,:32].mean(),late=phases[:,:,-32:].mean())
            if policy in ('online','fixed') and os.path.exists('native_cognition_246_results.json'):
                with open('native_cognition_246_results.json') as fp:
                    assert np.allclose(v,json.load(fp)['sets'][key][policy]['streams'],atol=1e-12,rtol=0)
            print(key,policy,np.round([a[0],d.mean(),row['se'],*a[4:]],4))
    np.savez_compressed('native_cognition_247_weights.npz',**checkpoint)
    with open('native_cognition_247_results.json','w') as fp:json.dump(report,fp,indent=2)
if __name__=='__main__':
    train=data()
    test=dict(ordered=np.stack([stream(i) for i in range(100,116)]),clean=np.stack([np.vstack([block(740000+20*i+j,(.02,.02,.95)) for j in range(18)]) for i in range(16)]))
    run(train,test)
