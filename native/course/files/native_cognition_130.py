"""Cost-sensitive decisions for Boolean structure expansion."""
import json
import numpy as np
from native_cognition_129 import rules

def data(rng, n, prevalence, noise):
    novel = rng.random(n) < prevalence
    targets = np.where(novel, rng.integers(32,len(rules),n), rng.integers(32,size=n))
    mask = np.zeros((n,16),dtype=int)
    order = rng.random((n,16)).argsort(axis=1)
    counts = rng.integers(8,15,n)
    for i in range(n):
        mask[i,order[i,:counts[i]]] = 1
    y = rules[targets] ^ (rng.random((n,16)) < noise)
    err = (counts[:,None] - ((1-2*y)*mask)@(1-2*rules.T))//2
    old,new = err[:,:32].min(1),err[:,32:].min(1)
    features = np.stack([old/counts,new/counts,(old-new)/counts,
        counts/16,(err[:,:32]==old[:,None]).mean(1)],axis=1)
    return features,novel,old,new

def run(seed):
    rng = np.random.default_rng(seed)
    blocks = [data(rng,4000,.5,noise) for noise in (0,.02,.08,.15)]
    X = np.concatenate([b[0] for b in blocks])
    y = np.concatenate([b[1] for b in blocks])
    W = rng.normal(0,.2,(5,24))
    b = np.zeros(24)
    v = rng.normal(0,.2,24)
    c = 0.
    for _ in range(1600):
        ix = rng.integers(len(X),size=256)
        h = np.tanh(X[ix]@W+b)
        p = 1/(1+np.exp(-np.clip(h@v+c,-40,40)))
        e = (p-y[ix])/len(ix)
        dh = e[:,None]*v*(1-h*h)
        dW,db,dv,dc = X[ix].T@dh,dh.sum(0),h.T@e,e.sum()
        W -= .05*dW
        b -= .05*db
        v -= .05*dv
        c -= .05*dc
    rows = []
    for noise in (0,.02,.08,.15):
        for prevalence in (.1,.5,.9):
            T,t,old,new = data(rng,3000,prevalence,noise)
            raw = 1/(1+np.exp(-np.clip(np.tanh(T@W+b)@v+c,-40,40)))
            # Adjust odds from the balanced training prior. Assumes prior shift.
            p = raw*prevalence/(raw*prevalence+(1-raw)*(1-prevalence))
            for cost in (.1,.5,1.):
                for method,decision in [('fixed',raw>=.5),
                    ('cost_sensitive',p>=cost),('error_threshold',old>=2)]:
                    fp = float(decision[~t].mean())
                    fn = float((~decision[t]).mean())
                    # Expansion always costs cost, missed novelty costs one.
                    loss = float(cost*decision.mean()+(t & ~decision).mean())
                    rows.append(dict(noise=noise,prevalence=prevalence,cost=cost,
                        method=method,false_alarm=fp,miss=fn,loss=loss))
    return rows

if __name__ == '__main__':
    runs = [run(s) for s in range(5)]
    means = []
    for group in zip(*runs):
        row = dict(group[0])
        for key in ('false_alarm','miss','loss'):
            row[key] = float(np.mean([r[key] for r in group]))
        means.append(row)
    with open('native_cognition_130_results.json','w') as f:
        json.dump(dict(seeds=5,results=means),f,indent=2)
    for method in ('fixed','cost_sensitive','error_threshold'):
        print(method,'mean loss',np.mean([r['loss'] for r in means if r['method']==method]))
