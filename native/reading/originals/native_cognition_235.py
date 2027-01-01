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
def examples():
    rng=np.random.default_rng(23500)
    for i in range(200):
        t=2+i%2;n=128
        h=rng.normal(0,.8,(n,4))@np.linalg.pinv(D)
        end=h
        for _ in range(t):end=advance(end)
        end=end.reshape(n,-1,8)@D
        g=end[np.arange(n),rng.integers(end.shape[1],size=n)]+rng.normal(0,.10,(n,4))
        y=dist(end,g[:,None]).reshape(n,12,-1).min(2)
        yield feat(h,g,t),y
def net(x,p):
    W,b,V,c,L,d=p
    a=np.maximum(x@W+b,0);h=np.maximum(a@V+c,0)
    return a,h,h@L+d
def train(seed):
    r=np.random.default_rng(seed%3)
    p=[r.normal(0,(2/i)**.5,(i,j)) if i else np.zeros(j) for i,j in [(9,96),(0,96),(96,96),(0,96),(96,12),(0,12)]]
    m=[0]*6;v=[0]*6
    for t in range(1,3501):
        idx=r.integers(len(X),size=128);x=X[idx]
        a,h,y=net(x,p);target=Y[idx];e=(y-target+(target.mean(1,keepdims=True) if seed<3 else 0))/y.size
        dh=(e@p[4].T)*(h>0);da=(dh@p[2].T)*(a>0)
        for j,d in enumerate([x.T@da,da.sum(0),a.T@dh,dh.sum(0),h.T@e,e.sum(0)]):
            m[j]=.9*m[j]+.1*d;v[j]=.999*v[j]+.001*d*d
            p[j]-=(.002 if t<2800 else .0005)*m[j]/(1-.9**t)/(np.sqrt(v[j]/(1-.999**t))+1e-8)
    return p
def search(h,g,p,width):
    n=len(h);ix=np.arange(n)[:,None];state=h[:,None];codes=np.zeros((n,1),int);cost=0
    for t in [3,2,1]:
        new=advance(state).reshape(n,-1,8);cost+=new.shape[1]
        codes=(12*codes[:,:,None]+np.arange(12)).reshape(n,-1)
        if p is None or t==1:
            score=dist(new@D,g[:,None])
        else:
            score=net(feat(state.reshape(-1,8),np.repeat(g,state.shape[1],axis=0),t),p)[2].reshape(n,-1)
        keep=score.argsort(1)[:,:width if t>1 else 1]
        codes=codes[ix,keep];state=new[ix,keep]
    return codes//np.array([144,12,1])%12,cost
def evaluate(z,g,h,p):
    out={}
    for name,policy,k in [('distance4',None,4),('distance8',None,8),('value1',p,1),('value4',p,4),('value8',p,8),('full',None,144)]:
        seq,c=search(h,g,policy,k)
        s=z
        for a in seq.T:s=env(s)[np.arange(len(s)),a]
        d=dist(s,g)
        out[name]=np.c_[d<=radius,d,np.full(len(d),c)]
    q=np.sort(net(feat(h,g,3),p)[2],axis=1)
    easy=q[:,1]-q[:,0]>.04
    out['adaptive']=np.zeros_like(out['value1'])
    for mask,width in [(easy,1),(~easy,8)]:
        if not mask.any():continue
        seq,c=search(h[mask],g[mask],p,width)
        s=z[mask]
        for a in seq.T:s=env(s)[np.arange(len(s)),a]
        d=dist(s,g[mask]);out['adaptive'][mask]=np.c_[d<=radius,d,np.full(len(d),c)]
    return out
def sense(z,i):
    r=np.random.default_rng(234+i)
    noise=r.normal(size=(3,len(z),12))@N;sensor=r.normal(0,.06,(3,len(z),128))
    return (np.tanh(z@M+noise[0])+sensor[0])@E
if __name__=='__main__':
    from multiprocessing import get_context
    X,Y=[np.vstack(v) for v in zip(*examples())]
    with get_context('fork').Pool(6) as pool:models=pool.map(train,range(6))
    np.savez_compressed('native_cognition_235_weights.npz',**{f'p{i}_{j}':a for i,p in enumerate(models) for j,a in enumerate(p)})
    old=json.load(open('native_cognition_234_results.json'))
    z,g=np.array(old['z']),np.array(old['goal'])
    h=np.vstack([sense(z[i:i+48],i) for i in range(0,len(z),48)])
    raw=[]
    for p in models:
        rows=[evaluate(z[i:i+48],g[i:i+48],h[i:i+48],p) for i in range(0,len(z),48)]
        raw.append({k:np.vstack([a[k] for a in rows]).tolist() for k in rows[0]})
    assert np.allclose(np.array(raw[0]['full'])[:,1],np.array(old['raw']['open'])[:,1])
    for k in raw[0]:
        a=np.mean([r[k] for r in raw[3:]],0)
        print(k,a[:1024].mean(0),a[1024:].mean(0))
    json.dump(dict(training=['centered']*3+['absolute']*3,columns=['hit','distance','expansions'],runs=raw),open('native_cognition_235_results.json','w'))
def extra():
    # Load trained nets and add matched-width controls, fresh goals at larger scale.
    w=np.load('native_cognition_235_weights.npz')
    path='native_cognition_235_results.json'
    data=json.load(open(path))
    old=json.load(open('native_cognition_234_results.json'))
    z,g=np.array(old['z']),np.array(old['goal'])
    def distance8(z,g):
        h=sense(z,i);seq,c=search(h,g,None,8)
        for a in seq.T:z=env(z)[np.arange(len(z)),a]
        d=dist(z,g);return np.c_[d<=radius,d,np.full(len(z),c)]
    chunks=[]
    for i in range(0,len(z),48):chunks.append(distance8(z[i:i+48],g[i:i+48]))
    d8=np.vstack(chunks)
    for row in data['runs']:row['distance8']=d8.tolist()
    print('distance8',d8[:1024].mean(0),d8[1024:].mean(0))
    rng=np.random.default_rng(123500)
    z=rng.normal(0,1.25,(480,4));g=z
    for j in range(3):g=env(g)[np.arange(len(z)),rng.integers(12,size=len(z))]
    data['fresh']=[]
    for seed in range(3,6):
        p=[w[f'p{seed}_{j}'] for j in range(6)]
        rows=[evaluate(z[i:i+48],g[i:i+48],sense(z[i:i+48],5000+i),p) for i in range(0,len(z),48)]
        data['fresh'].append({k:np.vstack([a[k] for a in rows]).tolist() for k in rows[0]})
    for k in ['value8','distance8','full']:
        print(k,np.mean([a[k] for a in data['fresh']],axis=(0,1)))
    json.dump(data,open(path,'w'))
if __name__=='__main__':extra()
