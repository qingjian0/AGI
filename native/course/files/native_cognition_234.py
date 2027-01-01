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
def tasks(seed,b):
    rng=np.random.default_rng(seed);z=rng.normal(0,.75,(b,4))
    y=env(z);target=env(env(y)).reshape(b,-1,4)
    g=target[np.arange(b),rng.integers(1728,size=b)]
    valid=(dist(target,g[:,None])<=radius).reshape(b,12,144).any(2)
    assert valid.any(1).all()
    away=dist(y,g[:,None])>dist(z,g)[:,None]
    return z,g,((~valid)|away).all(1)&(dist(z,g)>radius),dist(z,g)>radius
def dataset():
    a=[];b=[]
    for i in range(500):
        z,g,h,valid=tasks(23400+i,128)
        h&=(dist(env(z),g[:,None]).min(1)>radius)&(dist(env(env(z)),g[:,None,None]).min((1,2))>radius)
        if len(a)<1024:a.extend(zip(z[valid],g[valid]))
        elif len(b)<200:b.extend(zip(z[h],g[h]))
        else:break
    assert len(b)>=200
    return np.array(a[:1024]+b[:200]).transpose(1,0,2)
def advance(h):
    return .97*h[...,None,:]+B+np.einsum('...i,aij->...aj',np.tanh(h),G)
def search(h,g,d,width=None,robust=False):
    n=len(h);ix=np.arange(n)
    if robust:
        delta=np.vstack([np.eye(4),-np.eye(4)])@np.linalg.pinv(D)*.25
        states=h[:,None,None,:]+delta[None,:,None,:]
    else:states=h[:,None,None,:]
    codes=np.zeros((n,1),int);cost=0
    for t in range(d):
        states=advance(states).reshape(n,states.shape[1],-1,8)
        cost+=states.shape[1]*states.shape[2]
        codes=(12*codes[:,:,None]+np.arange(12)).reshape(n,-1)
        errors=dist(states@D,g[:,None,None])
        score=errors.mean(1)+(.5*errors.std(1) if robust else 0)
        if width and t<d-1:
            take=score.argsort(1)[:,:width]
            states=states[ix[:,None,None],np.arange(states.shape[1])[None,:,None],take[:,None,:]]
            codes=codes[ix[:,None],take]
    k=score.argmin(1)
    seq=codes[ix,k,None]//(12**np.arange(d-1,-1,-1))%12
    return seq,cost
def simulate(z0,g,seed):
    rng=np.random.default_rng(234+seed)
    n=len(g);ix=np.arange(n)
    noise=rng.normal(size=(3,n,12))@N;sensor=rng.normal(0,.06,(3,n,128))
    def sense(z,t):return (np.tanh(z@M+noise[t])+sensor[t])@E
    result={}
    for mode in ['random','greedy','depth2','beam4','open','replan','fusion','adaptive','robust','state_oracle']:
        z=z0.copy();h=sense(z,0);cost=np.zeros(n);actions=[];trace=[dist(z,g)]
        for t in range(3):
            if t and mode not in ['open','random']:
                obs=sense(z,t);h=.65*h+.35*obs if mode=='fusion' else obs
            if mode=='state_oracle':h=z@np.linalg.pinv(D)
            if mode=='random':a=rng.integers(12,size=n)
            elif mode=='open' and t:a=seq[:,t]
            elif mode=='adaptive':
                seq,c=search(h,g,1);cost+=c;a=seq[:,0].copy()
                if t<2:
                    errors=np.sort(dist(advance(h)@D,g[:,None]),axis=1)
                    mask=(errors[:,1]-errors[:,0]<.10)|(errors[:,0]>.45)
                    if mask.any():
                        deep,c=search(h[mask],g[mask],3-t);cost[mask]+=c;a[mask]=deep[:,0]
            else:
                depth=min(3-t,{'greedy':1,'depth2':2}.get(mode,3))
                seq,c=search(h,g,depth,4 if mode=='beam4' else None,mode=='robust')
                a=seq[:,0];cost+=c
            h=advance(h)[ix,a];z=env(z)[ix,a];actions.append(a);trace.append(dist(z,g))
        result[mode]=np.c_[trace[-1]<=radius,trace[-1],cost,trace[1]>trace[0],np.array(actions).T,np.array(trace).T]
    return result
if __name__=='__main__':
    z,g=dataset()
    runs=[simulate(z[i:i+48],g[i:i+48],i) for i in range(0,len(z),48)]
    raw={m:np.vstack([o[m] for o in runs]) for m in runs[0]}
    for m,a in raw.items():print(m,np.round(a[:1024,:4].mean(0),4),np.round(a[1024:,:4].mean(0),4))
    json.dump(dict(columns='hit final_distance state_expansions first_away action0 action1 action2 d0 d1 d2 d3'.split(),ordinary=1024,hard=200,z=z.tolist(),goal=g.tolist(),raw={m:a.tolist() for m,a in raw.items()}),open('native_cognition_234_results.json','w'))
