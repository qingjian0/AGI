"""NumPy CPU. Online block predictions. Baseline x+2 subtracted."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,json,itertools
grid=[('h',t) for t in np.arange(6.5,9.51,.25)]+[('w',t) for t in np.arange(.8,3.01,.05)]
def features(x):
    return np.array([[np.maximum(x-t,0),0*x] if k=='h' else [np.sin(t*x),np.cos(t*x)] for k,t in grid])
def fit(x,y):
    A=features(x)
    c=np.einsum('n,gnk->gk',y,np.linalg.pinv(A))
    loss=((np.einsum('gk,gkn->gn',c,A)-y)**2).sum(1)
    score=loss+np.array([2 if k=='h' else 3 for k,t in grid])*np.log(len(x))
    i=score.argmin()
    return [(int(i),c[i])] if score[i]<y@y else []
def pred(A,m):
    return sum((c@A[i] for i,c in m),np.zeros(A.shape[-1]))
from functools import lru_cache
def run(seed,shuffle=False):
    r=np.random.default_rng(seed)
    t=r.uniform(7,8.5);w=r.uniform(1,2.8);p=r.uniform(0,6.28)
    lengths=r.integers(35,56,6)
    stage=np.repeat(np.arange(6),lengths)
    if shuffle:stage=r.permutation(6)[stage]
    a,b=np.array([(0,0),(1,0),(0,1),(1,1),(0,0),(1,-1)])[stage].T
    x=r.uniform(1,11,len(stage))
    clean=a*2*np.maximum(x-t,0)+b*1.25*np.sin(w*x+p)
    y=clean+r.normal(size=len(x))
    A=features(x)
    @lru_cache(None)
    def learn(lo,end):
        return fit(x[lo:end],y[lo:end])
    def stream(mode):
        bank={};m=[];start=0;alarms=[];forecast=np.zeros(len(x))
        for j in range(0,len(x),4):
            end=min(j+4,len(x))
            forecast[j:end]=pred(A[:,:,j:end],m)
            if end<8:continue
            if mode!='no_reset' and end-start>=20:
                err=y[end-8:end]-pred(A[:,:,end-8:end],m)
                if err@err>22:
                    start=end-8;alarms.append(end)
            lo=max(start,end-40)
            fresh=learn(lo,end)
            opts=[[],fresh]
            for signs in itertools.product([0,1,-1],repeat=len(bank)):
                if mode=='no_mix' and sum(map(abs,signs))>1:continue
                opts.append([(i,s*c) for (i,c),s in zip(bank.values(),signs) if s])
            def cost(model):
                e=y[lo:end]-pred(A[:,:,lo:end],model)
                return e@e+2*len(model)
            m=min(opts,key=cost)
            if mode!='no_bank' and end-lo>=24 and fresh and cost([])-cost(fresh)>16:
                i,c=fresh[0]
                bank.setdefault(grid[i][0],(i,c))
        return forecast,alarms
    return x,y,clean,stage,stream('full')[0]
def phi(x):
    centers=np.linspace(1,11,11,dtype='f')
    return np.concatenate([np.maximum(x[...,None]-7.75,0)/3,np.exp(-1.5*(x[...,None]-centers)**2)],-1)
def batch(r,mixed=False):
    n=48
    t=r.uniform(7,8.5,(n,1));w=r.uniform(1,2.8,(n,1));p=r.uniform(0,6.28,(n,1))
    stage=(np.arange(260)[None,:,None]>=r.integers(35,56,(n,5)).cumsum(1)[:,None,:]).sum(2)
    if mixed:
        perm=r.random((n,6)).argsort(1)
        stage=np.where(r.random((n,1))<.5,stage,np.take_along_axis(perm,stage,axis=1))
    a,b=np.array([(0,0),(1,0),(0,1),(1,1),(0,0),(1,-1)])[stage].T.reshape(2,260,n).transpose(0,2,1)
    x=r.uniform(1,11,(n,260))
    y=a*2*np.maximum(x-t,0)+b*1.25*np.sin(w*x+p)+r.normal(size=x.shape)
    return x.reshape(n,65,4).transpose(1,0,2).astype('f'),y.reshape(n,65,4).transpose(1,0,2).astype('f')
def net(x,y,P,train=False,blind=False):
    W,V=P
    f=phi(x)
    z=np.concatenate([(f*y[...,None]).sum(2)/3,f.sum(2)/2,np.ones((*x.shape[:2],1),'f')],-1)
    if blind:z[:,:,:12]=0
    h=np.zeros((x.shape[1],32),'f');cache=[];out=[]
    for u,q in zip(z,f):
        out.append(((h@V)[:,None,:]*q).sum(2))
        s=np.concatenate([h,u],1)
        c,g=np.split(s@W,2,1)
        c=np.tanh(c);g=1/(1+np.exp(-g))
        cache.append((s,h,c,g))
        h=h+g*(c-h)
    if not train:return np.array(out)
    e=np.array(out)-y
    dW=np.zeros_like(W);dV=np.zeros_like(V);dh=np.zeros_like(h)
    for (s,h,c,g),dv in zip(cache[::-1],((e[...,None]*f).sum(2)/e.size)[::-1]):
        dV+=h.T@dv
        da=np.concatenate([dh*g*(1-c*c),dh*(c-h)*g*(1-g)],1)
        dW+=s.T@da
        dh=dh*(1-g)+(da@W.T)[:,:32]+dv@V.T
    return [dW,dV]
def train(seed):
    r=np.random.default_rng(219000+seed)
    P=[r.normal(0,.12,shape).astype('f') for shape in [(57,64),(32,12)]]
    m=[0,0];v=[0,0]
    for i in range(1,1201):
        for j,d in enumerate(net(*batch(r,seed>=3),P,True)):
            m[j]=.9*m[j]+.1*d;v[j]=.999*v[j]+.001*d*d
            P[j]-=(.006 if i<1000 else .002)*m[j]/(1-.9**i)/(np.sqrt(v[j]/(1-.999**i))+1e-8)
    return P
def evaluate(P,shuffle):
    data=[run(31900+i,shuffle) for i in range(120)]
    def pad(i):return np.array([np.pad(d[i],(0,332-len(d[i]))) for d in data],'f').reshape(120,83,4).transpose(1,0,2)
    x,y=pad(0),pad(1)
    forecasts=[np.array([net(x,y,p,blind=b).transpose(1,0,2).reshape(120,-1) for p in P]) for b in [False,True]]
    rows=[]
    for i,(_,_,target,stage,base) in enumerate(data):
        def score(pred):
            e=(target-pred[:len(target)])**2
            return [np.sqrt(e.mean())]+[np.sqrt(e[stage==j].mean()) for j in range(6)]
        rows.append([score(base)]+[score(pred[i]) for group in forecasts for pred in group])
    a=np.array(rows)
    print(shuffle,a.mean(0)[:,0],a.mean(0)[0],a[:,1:4].mean((0,1)))
    return a.tolist()
if __name__=='__main__':
    from multiprocessing import Pool
    with Pool(3) as pool:P=pool.map(train,range(6))
    np.savez('native_cognition_219_weights.npz',W=np.stack([p[0] for p in P]),V=np.stack([p[1] for p in P]))
    results=dict(models=['218','seed0','seed1','seed2','mixed3','mixed4','mixed5']+[f"blind{i}" for i in range(6)],columns=['total','base','hinge','wave','sum','return','difference'],standard=evaluate(P,False),shuffled=evaluate(P,True))
    json.dump(results,open('native_cognition_219_results.json','w'))
