"""Bayesian experimental design for sparse binary action interactions. NumPy."""
import numpy as np,json,itertools
PAIRS=list(itertools.combinations(range(6),2))
K=len(PAIRS)
def entropy(p):
    p=np.clip(p,1e-12,1-1e-12)
    return -p*np.log2(p)-(1-p)*np.log2(1-p)
def trial(r,mode,budget,noise):
    # Each pair either has an interaction or does not. Independent prior.
    truth=r.random(K)<.2
    p=np.full(K,.2)
    # Pre-generated independent noisy results per pair and repeat.
    obs=truth[:,None]^(r.random((K,budget))<noise)
    counts=np.zeros(K,int)
    for t in range(budget):
        if mode=='random': j=r.integers(K)
        elif mode=='round_robin': j=t%K
        else:
            # Known binary symmetric observation channel.
            gain=entropy(noise+(1-2*noise)*p)-entropy(noise)
            j=r.choice(np.flatnonzero(np.isclose(gain,gain.max(),atol=1e-12,rtol=0)))
        z=obs[j,counts[j]];counts[j]+=1
        l1=1-noise if z else noise
        l0=noise if z else 1-noise
        p[j]=p[j]*l1/(p[j]*l1+(1-p[j])*l0)
    h=p>=.5
    return [np.mean(h==truth),np.mean((p-truth)**2),np.array_equal(h,truth),
            np.sum(h&truth),np.sum(h&~truth),np.sum(~h&truth),entropy(p).mean(),
            np.count_nonzero(counts)]
def run(seed):
    r=np.random.default_rng(seed);out={}
    for noise in [.05,.2,.4]:
        for budget in [8,16,32,64]:
            for mode in ['random','round_robin','gain']:
                vals=[trial(r,mode,budget,noise) for _ in range(1000)]
                out[f'{noise}/{budget}/{mode}']=np.mean(vals,0).tolist()
    return out
if __name__=='__main__':
    raw=[run(i) for i in range(5)]
    mean={k:np.mean([r[k] for r in raw],0).tolist() for k in raw[0]}
    with open('native_cognition_170_results.json','w') as f:
        json.dump(dict(columns=['accuracy','brier','exact','tp','fp','fn','entropy','pairs_tested'],
           pairs=PAIRS,seeds=list(range(5)),mean=mean,raw=raw),f,indent=2)
    for k,v in mean.items():
        if k.startswith('0.2/'): print(k,np.round(v,4))
