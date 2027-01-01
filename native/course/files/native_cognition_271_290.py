"""NumPy CPU, train and evaluate from scratch. Run python3 native_cognition_271_290.py."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,json,itertools
def init(seed):
    r=np.random.default_rng(seed)
    return [r.normal(0,.4,(4,12)),r.normal(0,.1,12),r.normal(0,.1,12)]
def step(p,x,y,P):
    W,b,v=P
    match=(x==y[:,None]).astype(float)
    surprise=1-(p*match).sum(1,keepdims=True)
    z=np.stack([2*match-1,np.log(p+1e-8)/4,p,surprise+0*p],2)
    h=np.tanh(z@W+b)
    l=np.log(p+1e-8)+h@v
    a=np.exp(l-l.max(1,keepdims=True))
    return a/a.sum(1,keepdims=True),(z,h,match)
def lossgrad(P,X,Y):
    # Prediction loss on the executed probe BEFORE seeing its noisy response.
    t,n,k=X.shape
    p=np.full((n,k),1/k);cache=[];loss=0
    for x,y in zip(X,Y):
        a,C=step(p,x,y,P)
        lik=.1+.8*C[2]
        prob=(p*lik).sum(1,keepdims=True)
        loss-=np.log(prob).mean()/t
        cache.append((p,a,C,-lik/prob/(n*t)))
        p=a
    W,b,v=P
    grads=[np.zeros_like(q) for q in P];d=np.zeros_like(p)
    for p,a,(z,h,m),g in reversed(cache):
        dl=a*(d-(a*d).sum(1,keepdims=True))
        dh=dl[:,:,None]*v*(1-h*h)
        grads[2]+=(dl[:,:,None]*h).sum((0,1))
        grads[1]+=dh.sum((0,1))
        grads[0]+=z.reshape(-1,4).T@dh.reshape(-1,len(v))
        dz=dh@W.T
        d=g+(dl+dz[:,:,1]/4)/(p+1e-8)+dz[:,:,2]-m*dz[:,:,3].sum(1,keepdims=True)
    return loss,grads
def lib(k,extra=False):
    a=(np.arange(2**k)[:,None]>>np.arange(k))&1
    z=a[:,np.array(list(itertools.combinations(range(k),3)))].sum(2)
    return np.column_stack([a,z>=2,z%2]+([z==3] if extra else [])).astype(float)
def policy(p,X,A):
    mass=(X*p[:,None,:]).sum(2)
    h=np.tanh((2*mass[:,:,None]-1)*A[0]+A[1])
    q=h@A[2];q=np.exp(q-q.max(1,keepdims=True))
    return q/q.sum(1,keepdims=True),mass,h
def train(seed):
    r=np.random.default_rng(seed+710)
    P=init(seed);A=[r.normal(0,.6,12) for _ in range(3)]
    n=24;t=14;L=lib(5);k=L.shape[1];i=np.arange(n)
    m=[0]*6;v=[0]*6;logs=[]
    for it in range(1,251):
        p=np.full((n,k),1/k);truth=r.integers(k,size=n)
        X=[];Y=[];g=[0]*3
        for j in range(t):
            if j==7:truth=np.where(r.random(n)<.45,r.integers(k,size=n),truth)
            candidates=L[r.integers(len(L),size=(n,10))]
            pi,mass,h=policy(p,candidates,A)
            a=(pi.cumsum(1)<r.random((n,1))).sum(1)
            x=candidates[i,a]
            y=(x[i,truth]+(r.random(n)<.1))%2
            X.append(x);Y.append(y)
            new,_=step(p,x,y,P)
            # Simulator-only training reward from independent labelled queries.
            probe=L[r.integers(len(L),size=(n,12))]
            label=probe[i,:,truth]
            def error(z):return (((probe*z[:,None,:]).sum(2)-label)**2).mean(1)
            gain=error(p)-error(new)
            d=(pi-np.eye(10)[a])*gain[:,None]/(t*n)
            dh=d[:,:,None]*A[2]*(1-h*h)
            g[0]+=(dh*(2*mass[:,:,None]-1)).sum((0,1))
            g[1]+=dh.sum((0,1));g[2]+=(d[:,:,None]*h).sum((0,1))
            p=new
        loss,G=lossgrad(P,np.array(X),np.array(Y))
        logs.append(loss)
        for j,(w,d) in enumerate(zip(P+A,G+g)):
            m[j]=.9*m[j]+.1*d;v[j]=.999*v[j]+.001*d*d
            w-=(.012 if j<3 else .025)*m[j]/(1-.9**it)/(np.sqrt(v[j]/(1-.999**it))+1e-8)
    return P+A,logs

def test(params,k,scene,mode,n=128):
    L=lib(k,scene=='expanded' or mode=='grow')
    full=lib(k,True);base=lib(k).shape[1]
    r=np.random.default_rng(952+k)
    i=np.arange(n);p=np.full((n,L.shape[1]),1/L.shape[1])
    truth=r.integers(base,size=n)
    other=(truth+r.integers(1,base,size=n))%base
    novel=r.integers(base,full.shape[1],size=n)
    if scene in ('missing','expanded'):truth=novel
    out=[]
    grow=mode=='grow'
    opened=np.zeros(n,bool)
    ll=np.zeros((n,len(full.T)))
    if grow:
        p[:,base:]=0;p[:,:base]=1/base
    for t in range(32):
        if t==16 and scene=='switch':truth=other
        idx=r.integers(len(L),size=(n,12))
        X=L[idx]
        pi,mass,h=policy(p,X,params[3:])
        a=pi.argmax(1)
        if mode=='random':a=np.zeros(n,int)
        if mode in ('bayes','balance','static'):a=abs(mass-.5).argmin(1)
        x=X[i,a];y=(full[idx[i,a],truth]+(r.random(n)<.1))%2
        if mode in ('bayes','static'):
            p*=np.where(x==y[:,None],.9,.1)
            p/=p.sum(1,keepdims=True)
            if mode=='bayes':p=.96*p+.04/p.shape[1]
        else:
            if mode=='reset':p.fill(1/p.shape[1])
            if mode=='shuffle':y=np.roll(y,1)
            p,_=step(p,x,y,params[:3])
        if grow:
            ll+=np.log(np.where(x==y[:,None],.9,.1))
            def evidence(z):
                return np.log(np.exp(z).mean(1))
            new=(~opened)&(evidence(ll[:,base:])-evidence(ll[:,:base])>np.log(10))
            opened|=new
            p[~opened,base:]=0
            p[new]=np.exp(ll[new])
            p/=p.sum(1,keepdims=True)
        assert np.allclose(p.sum(1),1)
        guess=p.argmax(1)
        out.append(guess==truth)
    acc=(L[:,guess]==full[:,truth]).mean(0)
    return np.array(out).T,acc,opened.mean()
def run():
    logs=[];states={}
    for seed in range(3):
        ps,l=train(seed);logs.append(l)
        for j,w in enumerate(ps):states[f's{seed}_{j}']=w
        print(seed,np.mean(l[:20]),np.mean(l[-20:]),flush=True)
    np.savez('native_cognition_271_290_weights.npz',**states)
    states=np.load('native_cognition_271_290_weights.npz')
    results=dict(training_loss=logs,tests={})
    for k,scene in [(6,'stable'),(10,'stable'),(6,'switch'),(6,'missing'),(6,'expanded')]:
        table=results['tests'][str(k)+scene]={}
        for mode in ['learned','random','reset','shuffle','balance','bayes','static']+(['grow'] if k==6 and scene in ('stable','missing') else []):
            a=[];b=[];opened=[]
            for seed in range(3):
                x,y,o=test([states[f's{seed}_{j}'] for j in range(6)],k,scene,mode)
                a.append(x);b.append(y);opened.append(o)
                if mode in ('bayes','static'):break
            a=np.array(a)
            table[mode]=dict(expanded=np.mean(opened),curve=a.mean((0,1)).tolist(),accuracy=np.mean(b),final_by_seed=a[:,:,-1].mean(1).tolist(),per_task=a[:,:,-1].mean(0).tolist())
            print(k,scene,mode,np.round([*a.mean((0,1))[[7,15,19,31]],np.mean(b)],3),flush=True)
        d=np.subtract(table['learned']['per_task'],table['random']['per_task'])
        table['delta_vs_random']=[d.mean(),d.std(ddof=1)/np.sqrt(len(d))]
    with open('native_cognition_271_290_results.json','w') as f:json.dump(results,f,indent=2)
if __name__=='__main__':run()
