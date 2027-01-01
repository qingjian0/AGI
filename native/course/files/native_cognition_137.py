"""Rule and exception learning from partial Boolean observations."""
import itertools
import json
import numpy as np

x = (np.arange(16)[:,None] >> np.arange(4)) & 1
aff = np.arange(32)
base = (((aff[:,None] >> np.arange(4)) & 1) @ x.T % 2) ^ (aff[:,None] >> 4)
exceptions = np.array([((x[:,i]==a)&(x[:,j]==b)).astype(int)
    for i,j in itertools.combinations(range(4),2) for a,b in itertools.product(range(2),repeat=2)])
hybrid = np.concatenate([base] + [base ^ e for e in exceptions])

def run(seed):
    rng = np.random.default_rng(seed)
    out = {}
    for rate in (0., .5, 1.):
        scores = {k:[] for k in ('rule','hybrid','nearest')}
        for _ in range(1000):
            target = base[rng.integers(32)].copy()
            if rng.random()<rate:
                target ^= exceptions[rng.integers(len(exceptions))]
            perm = rng.permutation(16)
            tr,te = perm[:10],perm[10:]
            e = (base[:,tr]!=target[tr]).sum(1)
            eh = (hybrid[:,tr]!=target[tr]).sum(1)
            # One extra error penalty for using an exception clause.
            penalized = eh + (np.arange(len(hybrid))>=32)
            predictions = [base[e.argmin(),te],hybrid[penalized.argmin(),te],
                target[tr[(x[te,None,:]!=x[tr][None,:,:]).sum(2).argmin(1)]]]
            for key,p in zip(scores,predictions):
                scores[key].append(float(np.mean(p==target[te])))
        out[str(rate)] = {k:float(np.mean(v)) for k,v in scores.items()}
    return out

if __name__ == '__main__':
    runs = [run(i) for i in range(5)]
    means = {r:{k:float(np.mean([s[r][k] for s in runs])) for k in runs[0][r]}
             for r in runs[0]}
    result = dict(means=means,runs=runs,tasks=15000,
        note="Fixed Boolean grammar, no neural training. Rate is fraction of tasks with an exception clause.")
    with open('native_cognition_137_results.json','w') as f:
        json.dump(result,f,indent=2)
    print(json.dumps(means,indent=2))
