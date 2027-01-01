import itertools
import json
import numpy as np

x = (np.arange(16)[:,None] >> np.arange(4)) & 1
basis = np.column_stack([np.ones(16,dtype=int), *x.T,
    *[x[:,i]*x[:,j] for i,j in itertools.combinations(range(4),2)]])
coeff = (np.arange(2048)[:,None] >> np.arange(11)) & 1
rules = coeff @ basis.T % 2

def run(seed):
    rng = np.random.default_rng(seed)
    scores = {m:[] for m in ('examples','rule','hybrid')}
    for _ in range(1000):
        target = rules[rng.integers(len(rules))]
        perm = rng.permutation(16)
        train,test = perm[:10],perm[10:]
        err = (rules[:,train]!=target[train]).sum(1)
        best = np.lexsort((coeff.sum(1),err))[0]
        pred = rules[best]
        dist = (x[test,None,:]!=x[train][None,:,:]).sum(2)
        nn = target[train[dist.argmin(1)]]
        residual = train[pred[train]!=target[train]][:2]
        hybrid = pred[test].copy()
        if len(residual):
            d = (x[test,None,:]!=x[residual][None,:,:]).sum(2)
            nearest = d.argmin(1)
            hybrid[d.min(1)<=1] = target[residual[nearest[d.min(1)<=1]]]
        for method,values in [('examples',nn),('rule',pred[test]),('hybrid',hybrid)]:
            scores[method].append(float(np.mean(values==target[test])))
    return {k:float(np.mean(v)) for k,v in scores.items()}

if __name__ == '__main__':
    runs = [run(s) for s in range(5)]
    result = dict(seeds=runs,tasks=5000,means={k:float(np.mean([r[k] for r in runs]))
        for k in runs[0]}, storage_bits=dict(examples=50,rule=11,hybrid_max=21),
        note="Logical payload bits only, excluding shared basis and metadata.")
    with open('native_cognition_136_results.json','w') as f:
        json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))
