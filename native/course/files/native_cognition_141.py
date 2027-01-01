"""Noise shift in active retesting. Requires lesson 140."""
import json
import numpy as np
from native_cognition_140 import train, features

def run(seed, noise, net, n=2000, budget=48):
    r=np.random.default_rng(seed)
    rows=np.arange(n)
    truth=r.integers(-1,16,n)
    truth[r.random(n)<.45]=-1
    latent=np.arange(16)[None,:]==truth[:,None]
    # Independent calibration measurements on a known reference.
    calibration=r.binomial(40,noise,size=n)
    estimated=np.clip((calibration+1)/42,.01,.49)
    result={}
    for mode in ('fixed_bayes','estimated_bayes','known_bayes','neural_fixed'):
        eps=(estimated if mode=='estimated_bayes' else
             np.full(n,noise if mode=='known_bayes' else .1))
        count=np.zeros((n,16),int)
        total=np.zeros_like(count)
        for step in range(budget):
            ll=(2*count-total)*np.log((1-eps)/eps)[:,None]
            weights=ll-np.log(16)
            norm=np.logaddexp(0,np.logaddexp.reduce(weights,axis=1,keepdims=True))
            q=np.exp(weights-norm)
            if mode=='neural_fixed':
                f,_=features(count,total)
                score=net(f)
            else:
                score=q*(1-q)
            idx=(score+r.random(score.shape)*1e-12).argmax(1)
            y=latent[rows,idx] ^ (r.random(n)<noise)
            count[rows,idx]+=y
            total[rows,idx]+=1
        ll=(2*count-total)*np.log((1-eps)/eps)[:,None]-np.log(16)
        detect=np.logaddexp.reduce(ll,axis=1)>0
        loc=ll.argmax(1)
        result[mode]=dict(detection=float(detect[truth>=0].mean()),
            false_alarm=float(detect[truth<0].mean()),
            location=float((detect & (loc==truth))[truth>=0].mean()))
    return result

if __name__=='__main__':
    runs={str(noise):[run(100+s,noise,train(s)) for s in range(5)]
          for noise in (.02,.1,.25,.4)}
    means={noise:{m:{k:float(np.mean([r[m][k] for r in rs]))
            for k in rs[0][m]} for m in rs[0]} for noise,rs in runs.items()}
    with open('native_cognition_141_results.json','w') as f:
        json.dump(dict(budget=48,calibration_cost=40,means=means,runs=runs),f,indent=2)
    print(json.dumps(means,indent=2))
