"""Repeated observations distinguish independent noise from a stable exception."""
import json
import numpy as np

def run(seed, repeats, noise=.1, n=5000):
    rng = np.random.default_rng(seed)
    # Known base rule, subtracted from observations. Zero means agreement.
    novel = rng.random(n)<.5
    point = rng.integers(16,size=n)
    latent = np.zeros((n,16),dtype=int)
    latent[np.arange(n),point] = novel
    obs = latent[:,:,None] ^ (rng.random((n,16,repeats))<noise)
    counts = obs.sum(2)
    # Likelihood ratio for flipping the prediction at each input.
    logratio = (2*counts-repeats)*np.log((1-noise)/noise)
    # Prior odds of any exception versus none are 1.
    weights = np.exp(logratio)
    evidence = weights.mean(1)
    posterior = evidence/(1+evidence)
    detect = posterior>.5
    estimated = logratio.argmax(1)
    pred = np.zeros_like(latent)
    pred[np.arange(n)[detect],estimated[detect]] = 1
    return dict(false_alarm=float(detect[~novel].mean()),
                detection=float(detect[novel].mean()),
                correct_location=float(np.mean((detect & (estimated==point))[novel])),
                clean_accuracy=float((pred==latent).mean()),
                base_accuracy=float((latent==0).mean()))

if __name__=='__main__':
    runs = {str(k):[run(s,k) for s in range(5)] for k in (1,3,7,15)}
    means = {k:{m:float(np.mean([r[m] for r in rows])) for m in rows[0]}
             for k,rows in runs.items()}
    result = dict(noise=.1,tasks_per_setting=25000,means=means,runs=runs)
    with open('native_cognition_138_results.json','w') as f:
        json.dump(result,f,indent=2)
    print(json.dumps(means,indent=2))
