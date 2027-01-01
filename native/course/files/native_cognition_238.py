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

def play(y,k,decay):
    rng=np.random.default_rng(780)
    n,t,_=y.shape
    wins=np.zeros((n,k));loss=wins.copy()
    rows=np.arange(n)
    hist=[]
    for j in range(t):
        a=(rng.beta(1+wins,1+loss)-cost[:k]).argmax(1)
        reward=y[rows,j,a]
        wins*=decay
        loss*=decay
        wins[rows,a]+=reward
        loss[rows,a]+=1-reward
        hist.append(np.stack([reward,cost[a],reward-cost[a]],1))
    return np.stack(hist,1)

def evaluate(y,k):
    fixed=y[:,:,:k]-cost[:k]
    best=fixed.mean((0,1)).argmax()
    base=fixed[:,:,best].mean(1)
    out=dict(best_fixed=names[best],fixed_utilities=fixed.mean((0,1)).tolist())
    for d in [1.,.99,.97]:
        h=play(y,k,d)
        u=h[:,:,2].reshape(len(y),6,192)[:,1:]
        diff=h[:,:,2].mean(1)-base
        out[str(d)]=dict(success_cost_utility=h.mean((0,1)).tolist(),first32=u[:,:,:32].mean(),last32=u[:,:,-32:].mean(),paired_delta=diff.tolist(),se=diff.std(ddof=1)/np.sqrt(len(y)))
    return out
if __name__=='__main__':
    y=np.stack([stream(i) for i in range(16)])
    shuffled=y.copy()
    rng=np.random.default_rng(23899)
    for row in shuffled:rng.shuffle(row)
    assert np.array_equal(y.sum(1),shuffled.sum(1))
    result={key+str(k):evaluate(data,k) for key,data in [('ordered',y),('shuffled',shuffled)] for k in [6,5]}
    with open('native_cognition_238_results.json','w') as f:json.dump(result,f,indent=2)
    for key,v in result.items():
        print(key,v['best_fixed'],max(v['fixed_utilities']))
        for d in ['1.0','0.99','0.97']:
            a=v[d];print(d,np.round(a['success_cost_utility']+[a['first32'],a['last32'],a['se']],4))
