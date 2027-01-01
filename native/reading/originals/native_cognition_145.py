"""Compare validation-selected posterior risk stopping with fixed budgets and information gain. Requires NumPy."""
import json
import numpy as np

def entropy(p):
    p=np.clip(p,1e-12,1-1e-12)
    return -p*np.log(p)-(1-p)*np.log1p(-p)

def value(p0,q,noise):
    # Conditional distribution of the next observation under H0 and H1.
    alt=np.clip(1-p0,1e-10,1)
    y0=noise
    y1=noise+(1-2*noise)*np.clip(q/alt,0,1)
    py=p0*y0+alt*y1
    return entropy(py)-p0*entropy(y0)-alt*entropy(y1)


# Same prior, likelihood, analytic query ranking and 240 cap as lesson 143.
def paths(seed,noise,n):
    r=np.random.default_rng(seed)
    truth=r.integers(1,17,n)
    truth[r.random(n)<.5]=0
    lp=np.tile(np.log([.5]+[.5/16]*16),(n,1))
    risk=[]; errors=[]; gains=[]
    for t in range(241):
        p=np.exp(lp-np.logaddexp.reduce(lp,axis=1,keepdims=True))
        risk.append(np.minimum(p[:,0],1-p[:,0]))
        errors.append((np.logaddexp.reduce(lp[:,1:],axis=1)>lp[:,0])!=(truth>0))
        if t==240:break
        scores=value(p[:,0,None],p[:,1:],noise)
        gains.append(scores.max(1))
        idx=(scores+r.random(scores.shape)*1e-12).argmax(1)
        y=(truth==idx+1)^(r.random(n)<noise)
        lp[np.arange(n),idx+1]+=np.where(y,1,-1)*np.log((1-noise)/noise)
    return np.array(risk),np.array(errors),np.array(gains)
def evaluate(data,cost):
    risk,err,gain=data
    n=err.shape[1]
    def score(t):
        t=np.broadcast_to(t,(n,))
        e=err[t,np.arange(n)].mean()
        return [e,t.mean(),e+cost*t.mean(),(t==0).mean(),(t==240).mean()]
    def first(mask):return np.vstack([mask,np.ones(n,bool)]).argmax(0)
    d={'analytic':score(first(gain<=cost))}
    for t in [0,16,32,48,64,96,128,160,192,240]:d[str(t)]=score(t)
    for h in [.001,.003,.005,.01,.02,.04,.06,.08,.1,.15,.2,.25,.3,.35,.4,.45]:
        d['risk'+str(h)]=score(first(risk[:-1]<=h))
    return d
if __name__=='__main__':
    import json
    print('error, mean observations, loss, immediate, cap; 5 seeds x 1000 test cases')
    out={}
    for noise in [.1,.25,.4]:
        dev=paths(14500,noise,3000)
        tests=[paths(14600+i,noise,1000) for i in range(5)]
        for cost in [.0005,.002]:
            v=evaluate(dev,cost)
            fixed=min((k for k in v if k.isdigit()),key=lambda k:v[k][2])
            stop=min((k for k in v if k.startswith('risk')),key=lambda k:v[k][2])
            test=[evaluate(t,cost) for t in tests]
            print(noise,cost,flush=True)
            row={}
            for k in dict.fromkeys(['48','analytic',fixed,stop]):
                a=np.array([z[k] for z in test])
                print(k,a.mean(0).round(5),'loss sd',round(a[:,2].std(ddof=1),5))
                row[k]=a.tolist()
            out[str((noise,cost))]=dict(fixed=fixed,stop=stop,runs=row)
    with open('native_cognition_145_results.json','w') as f:json.dump(out,f,indent=2)
