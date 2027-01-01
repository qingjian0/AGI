"""Python 3, NumPy. Bayesian query selection in a finite hinge family."""
import numpy as np,json
rules=[(0,0)]+[(t,b) for t in range(1,7) for b in [1,2,3]]
def predict(x):
    return np.array([x+2+b*np.maximum(x-t,0) for t,b in rules])
x=np.arange(1,11,.5)
F=predict(x)
test=np.arange(1.25,12,.5)
T=predict(test)
# Integer bins of noiseless candidate outputs, per query
M=np.eye(45)[np.floor(F).astype(int)].transpose(1,0,2)
cost=1+(x>5).astype(int)+2*(x>8)
methods=['fixed_high','random','variance','entropy','entropy_per_cost']
def trial(seed,true,budget,method):
    rng=np.random.default_rng(214000+seed*100+true)
    y=F[true]+rng.normal(size=len(x))
    logp=np.zeros(len(rules))
    used=np.zeros(len(x),bool);path=[];left=budget
    while True:
        p=np.exp(logp-logp.max());p/=p.sum()
        valid=np.flatnonzero((~used)&(cost<=left))
        if not len(valid):break
        if method=='fixed_high':j=valid[-1]
        elif method=='random':j=rng.choice(valid)
        else:
            if method=='variance':v=p@(F**2)-(p@F)**2
            else:
                bins=p@M
                v=-(bins*np.log(bins+1e-100)).sum(1)
                if method=='entropy_per_cost':v/=cost
            j=valid[v[valid].argmax()]
        used[j]=True;left-=cost[j];path.append(float(x[j]))
        logp-=.5*(F[:,j]-y[j])**2
    assert left>=0 and len(set(path))==len(path)
    return [int(p.argmax()==true),float(np.mean((p@T-T[true])**2)**.5),len(path),int(budget-left),path]
out=dict(rules=rules,columns=['correct','rmse','queries','spent','path'],order='seed then rule',results={})
for budget in [4,8,12]:
    a={}
    for m in methods:
        rows=[trial(s,i,budget,m) for s in range(50) for i in range(len(rules))]
        stats=np.array([r[:4] for r in rows])
        print(budget,m,stats.mean(0),rows[0][-1][0])
        a[m]=dict(mean=stats.mean(0).tolist(),raw=rows)
    out['results'][budget]=a
json.dump(out,open('native_cognition_214_results.json','w'))
