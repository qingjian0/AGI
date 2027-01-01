"""CPU NumPy. From scratch, no pretrained files. Run with python3 native_cognition_249_252.py."""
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
def batch(r,n=32,t=20,k=6):
    X=r.integers(2,size=(t,n,k))
    j=r.integers(k,size=n);Y=[]
    for x in X:
        j=np.where(r.random(n)<.055,r.integers(k,size=n),j)
        Y.append(x[np.arange(n),j]^(r.random(n)<.1))
    return X,np.array(Y)
def train(seed):
    P=init(seed);r=np.random.default_rng(5010+seed)
    val=batch(np.random.default_rng(777),256)
    start=lossgrad(P,*val)[0]
    test=batch(r,5,8)
    g=lossgrad(P,*test)[1];errors=[]
    for w,d in zip(P,g):
        u=r.normal(size=w.shape);eps=1e-5
        w+=eps*u;hi=lossgrad(P,*test)[0]
        w-=2*eps*u;lo=lossgrad(P,*test)[0];w+=eps*u
        errors.append(abs((hi-lo)/(2*eps)-(u*d).sum()))
    assert max(errors)<1e-6
    m=[0]*3;v=[0]*3
    for t in range(1,501):
        _,g=lossgrad(P,*batch(r))
        for j,w in enumerate(P):
            m[j]=.9*m[j]+.1*g[j];v[j]=.999*v[j]+.001*g[j]**2
            w-=.014*m[j]/(1-.9**t)/(np.sqrt(v[j]/(1-.999**t))+1e-8)
    return P,dict(start=start,end=lossgrad(P,*val)[0],gradient_error=max(errors))
if __name__=='__main__':
    params={};logs=[]
    for seed in range(3):
        P,l=train(seed);logs.append(l);print(seed,l,flush=True)
        for j,w in enumerate(P):params[f'p{seed}_{j}']=w
    np.savez('native_cognition_249_252_weights.npz',**params)
    training_logs=logs

def library(k,mixed):
    masks=np.eye(k,dtype=np.int16)
    if mixed:
        triples=np.array(list(itertools.combinations(range(k),3)))
        masks=np.vstack([masks,masks[triples].sum(1)])
    return masks
def evaluate(k,scenario,method,P=None,mixed=False,n=256,seed=710):
    r=np.random.default_rng(seed)
    H=library(k,mixed);nt=len(H);rows=np.arange(n)
    p=np.full((n,nt),1/nt)
    # Parity of an odd number of true parents. Natural inputs all equal.
    parents=np.argsort(r.random((n,k)),axis=1)
    truth=np.eye(k,dtype=np.int16)[parents[:,0]]
    if method=='expand':
        p[:,:k]=1/k
        p[:,k:]=0
    natural=r.integers(2,size=(n,32))
    noise=r.random((n,32))<.1
    factual=natural^noise
    hist=[]
    # A static evidence monitor compares uniform mixtures in the two families.
    # While the smaller model is used, archive probes for replay on expansion.
    loglik=np.zeros_like(p)
    expanded=np.zeros(n,bool)
    archive=[]
    expansion=[]
    for t in range(32):
        if t==16 and scenario=='switch':truth=np.eye(k,dtype=np.int16)[parents[:,1]]
        if scenario=='triple':truth=np.eye(k,dtype=np.int16)[parents[:,:3]].sum(1)
        assert np.all((truth.sum(1)%2)==1)
        candidates=r.integers(2,size=(n,16,k),dtype=np.int16)
        query=r.integers(2,size=(n,k),dtype=np.int16)
        eps=r.random(n)<.1
        if method=='observe':
            x=np.repeat(natural[:,t,None],k,1)
            eps=noise[:,t]
        elif method=='random':x=candidates[:,0]
        else:
            votes=candidates if not mixed else (candidates@H.T)%2
            mass=(votes*p[:,None,:]).sum(2)
            x=candidates[rows,abs(mass-.5).argmin(1)]
        y=((x*truth).sum(1)%2)^eps
        event=x if not mixed else x@H.T%2
        if method=='expand':
            archive.append((event,y))
            loglik+=np.log(np.where(event==y[:,None],.9,.1))
            def evidence(v):
                m=v.max(1)
                return m+np.log(np.exp(v-m[:,None]).mean(1))
            new=(~expanded)&(evidence(loglik[:,k:])-evidence(loglik[:,:k])>np.log(5))
            if t==0:p[:,:k]=1/k;p[:,k:]=0
            p=step(p,event,y,P)[0]
            p[~expanded,k:]=0
            p/=p.sum(1,keepdims=True)
            if new.any():
                v=np.full((new.sum(),nt),1/nt)
                for obs,out in archive:v=step(v,obs[new],out[new],P)[0]
                p[new]=v
                expanded|=new
            expansion.append(expanded.mean())
        elif method=='observe':assert np.array_equal(y,factual[:,t])
        elif method in ('bayes','static'):
            p*=np.where(event==y[:,None],.9,.1)
            p/=p.sum(1,keepdims=True)
            if method=='bayes':p=.945*p+.055/nt
        else:p=step(p,event,y,P)[0]
        assert np.allclose(p.sum(1),1)
        # Evaluation only. Flip one lever to invert the natural outcome.
        pick=(p@H).argmax(1)
        goal=truth[rows,pick]
        # Abduction: factual XOR natural reveals this unit's exogenous noise.
        cf=((query*truth).sum(1)%2)^noise[:,t]
        vote=((query@H.T)%2*p).sum(1)
        guess=(vote>.5)^(factual[:,t]^natural[:,t])
        identity=(H[p.argmax(1)]==truth).all(1)
        hist.append(np.c_[goal,guess==cf,identity])
    a=np.stack(hist,1).astype(float)
    return dict(goal8=a[:,7,0].mean(),goal16=a[:,15,0].mean(),goal32=a[:,31,0].mean(),
                first4_after=a[:,16:20,0].mean(),last8=a[:,24:,0].mean(),
                cf32=a[:,31,1].mean(),exact32=a[:,31,2].mean(),
                expansion=expansion,curve=a.mean(0).tolist(),unit_goal16=a[:,15,0].tolist())
def main(logs):
    params=np.load('native_cognition_249_252_weights.npz')
    out=dict(training=logs,tests={})
    for k,scenario,mixed in [(6,'stable',False),(24,'stable',False),(6,'switch',False),(6,'triple',False),(6,'triple',True),(6,'stable',True)]:
        label=f'{k}_{scenario}_{int(mixed)}'
        table=out['tests'][label]={}
        for method in ['observe','random','active','static','bayes']+(['expand'] if mixed else []):
            runs=[evaluate(k,scenario,method,[params[f'p{s}_{j}'] for j in range(3)],mixed) for s in range(3 if method in ('random','active','expand') else 1)]
            summary={m:np.mean([row[m] for row in runs]) for m in list(runs[0])[:7]}
            if method=='expand':summary['expanded']=np.mean([v['expansion'][-1] for v in runs])
            table[method]=dict(summary=summary,runs=runs)
            print(label,method,np.round(list(summary.values()),3))
        delta=np.mean([v['unit_goal16'] for v in table['active']['runs']],0)-np.mean([v['unit_goal16'] for v in table['random']['runs']],0)
        table['paired_active_minus_random_16']=dict(delta=delta.mean(),se=delta.std(ddof=1)/np.sqrt(len(delta)))
    with open('native_cognition_249_252_results.json','w') as f:json.dump(out,f,indent=2)
if __name__=='__main__':main(training_logs)
