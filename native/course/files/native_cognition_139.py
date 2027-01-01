"""Active retesting with a known noise model and at most one exception."""
import json
import numpy as np

def run(seed, budget, method, n=3000):
    rng=np.random.default_rng(seed)
    truth=rng.integers(0,32,n)  # half null, half one exception
    truth=np.where(truth<16,0,truth-15)
    latent=np.zeros((n,16),dtype=int)
    rows=np.arange(n)
    latent[rows[truth>0],truth[truth>0]-1]=1
    # Prior: 1/2 no exception, 1/2 uniformly distributed over locations.
    logp=np.tile(np.log([.5]+[.5/16]*16),(n,1))
    hypotheses=np.vstack([np.zeros(16,dtype=int),np.eye(16,dtype=int)])
    for step in range(budget):
        if method=='uniform':
            idx=np.full(n,step%16)
        elif method=='random':
            idx=rng.integers(16,size=n)
        else:
            p=np.exp(logp-logp.max(1,keepdims=True))
            p/=p.sum(1,keepdims=True)
            q=p[:,1:]  # probability that each location is exceptional
            # Equal noise at each input makes information gain largest near q=1/2.
            idx=(q*(1-q)+rng.random(q.shape)*1e-12).argmax(1)
        y=latent[rows,idx] ^ (rng.random(n)<.1)
        agree=hypotheses[:,idx].T==y[:,None]
        logp+=np.where(agree,np.log(.9),np.log(.1))
    p=np.exp(logp-logp.max(1,keepdims=True))
    p/=p.sum(1,keepdims=True)
    detect=p[:,1:].sum(1)>.5
    loc=p[:,1:].argmax(1)+1
    return dict(false_alarm=float(detect[truth==0].mean()),
        detection=float(detect[truth>0].mean()),
        correct_location=float((detect & (loc==truth))[truth>0].mean()))

if __name__=='__main__':
    results={}
    for budget in (16,48,112,240):
        for method in ('uniform','random','active'):
            runs=[run(s,budget,method) for s in range(5)]
            results[f'{budget}_{method}']={k:float(np.mean([r[k] for r in runs])) for k in runs[0]}
    with open('native_cognition_139_results.json','w') as f:
        json.dump(dict(noise=.1,seeds=5,tasks_per_setting=15000,results=results),f,indent=2)
    print(json.dumps(results,indent=2))
