"""Run with Python 3 and NumPy. Each method sees the same noisy observations."""
import itertools, json
import numpy as np

x = (np.arange(16)[:, None] >> np.arange(4)) & 1
base = ((np.arange(32)[:, None] >> np.arange(4)) & 1) @ x.T % 2
base ^= np.arange(32)[:, None] >> 4
pairs = list(itertools.combinations(range(4), 2))
rules = np.vstack([base] + [base ^ (x[:, i]*x[:, j]) for i,j in pairs])
assert len(np.unique(rules, axis=0)) == 224

def trial(seed):
    rng = np.random.default_rng(seed)
    target = np.repeat(np.arange(224), 8)
    clean = rules[target]
    order = rng.random(clean.shape).argsort(axis=1)
    mask = order < 12
    noisy = clean ^ (rng.random(clean.shape) < .02)
    # Hamming distance on observed inputs only. Randomize ties within each group.
    errors = (12 - ((1-2*noisy)*mask) @ (1-2*rules.T))//2
    score = errors + rng.random(errors.shape)
    old = score[:,:32].argmin(1)
    fixed = pairs.index((0,3))+1
    choices = np.r_[0:32, fixed*32:(fixed+1)*32]
    alarm = errors[:,:32].min(1) >= 2
    methods = dict(old=old, fixed03=np.where(alarm,choices[score[:,choices].argmin(1)],old),
                   search=np.where(alarm,score.argmin(1),old), always=score.argmin(1))
    out = {}
    for name, pred in methods.items():
        for group, idx in [('known',target<32),('interaction',target>=32)]:
            out[name+'_'+group] = dict(n=int(idx.sum()),
                structure=float(np.mean(pred[idx]//32 == target[idx]//32)),
                exact=float(np.mean(pred[idx]==target[idx])),
                unseen=float(np.mean((rules[pred[idx]]==clean[idx])[~mask[idx]])))
    return out

if __name__ == '__main__':
    runs = [trial(i) for i in range(5)]
    means = {k:{m:float(np.mean([r[k][m] for r in runs])) for m in ('structure','exact','unseen')} for k in runs[0]}
    report = dict(pairs=pairs, noise=.02, observed=12, seeds=list(range(5)), means=means, runs=runs)
    with open('native_cognition_128_results.json','w') as f:
        json.dump(report,f,indent=2)
    print(means)
