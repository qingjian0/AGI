"""Sequential Bayesian retesting with a stopping rule."""
import json
import numpy as np

def run(seed, noise, adaptive, n=3000, cap=240):
    rng=np.random.default_rng(seed)
    truth=rng.integers(1,17,n)
    truth[rng.random(n)<.5]=0
    logp=np.tile(np.log([.5]+[.5/16]*16),(n,1))
    used=np.zeros(n,int)
    decision=np.full(n,-1,int)  # -1 means insufficient evidence
    hypotheses=np.vstack([np.zeros(16,int),np.eye(16,dtype=int)])
    limit=cap if adaptive else 48
    for _ in range(limit):
        rows=np.flatnonzero(decision<0)
        if not len(rows):
            break
        lp=logp[rows]
        p=np.exp(lp-np.logaddexp.reduce(lp,axis=1,keepdims=True))
        q=p[:,1:]
        idx=(q*(1-q)+rng.random(q.shape)*1e-12).argmax(1)
        y=hypotheses[truth[rows],idx] ^ (rng.random(len(rows))<noise)
        agree=hypotheses[:,idx].T==y[:,None]
        logp[rows]+=np.where(agree,np.log1p(-noise),np.log(noise))
        used[rows]+=1
        if adaptive:
            lp=logp[rows]
            p=np.exp(lp-np.logaddexp.reduce(lp,axis=1,keepdims=True))
            alt=p[:,1:].sum(1)
            decision[rows[alt>=.99]]=1
            decision[rows[p[:,0]>=.99]]=0
    lp=logp-np.logaddexp.reduce(logp,axis=1,keepdims=True)
    if not adaptive:
        decision[:]=(np.exp(lp[:,1:]).sum(1)>.5).astype(int)
    loc=lp[:,1:].argmax(1)+1
    return dict(mean_observations=float(used.mean()),
        false_alarm=float((decision[truth==0]==1).mean()),
        detection=float((decision[truth>0]==1).mean()),
        correct_location=float(((decision==1)&(loc==truth))[truth>0].mean()),
        undecided=float((decision<0).mean()))

if __name__=='__main__':
    runs={}
    for noise in (.1,.25,.4):
        for adaptive in (False,True):
            runs[f'{noise}_{ "adaptive" if adaptive else "fixed48"}']=[
                run(s,noise,adaptive) for s in range(5)]
    means={k:{m:float(np.mean([r[m] for r in rs])) for m in rs[0]} for k,rs in runs.items()}
    with open('native_cognition_142_results.json','w') as f:
        json.dump(dict(means=means,runs=runs,confidence=.99,adaptive_cap=240),f,indent=2)
    print(json.dumps(means,indent=2))
