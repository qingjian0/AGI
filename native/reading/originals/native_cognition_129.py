"""Train a neural gate to request structure expansion from observed errors."""
import itertools
import json
import numpy as np

x = (np.arange(16)[:, None] >> np.arange(4)) & 1
base = (((np.arange(32)[:, None] >> np.arange(4)) & 1) @ x.T % 2)
base ^= np.arange(32)[:, None] >> 4
pairs = list(itertools.combinations(range(4), 2))
rules = np.vstack([base] + [base ^ (x[:, i]*x[:, j]) for i,j in pairs])

def dataset(rng, n):
    target = rng.integers(len(rules), size=n)
    mask = np.zeros((n,16), dtype=int)
    order = rng.random((n,16)).argsort(axis=1)
    counts = rng.integers(8, 15, size=n)
    for i in range(n):
        mask[i,order[i,:counts[i]]] = 1
    noise = rng.choice([0., .02, .08], size=(n,1))
    y = rules[target] ^ (rng.random((n,16)) < noise)
    errors = (((1-2*y)*mask) @ (1-2*rules.T))
    errors = (counts[:,None] - errors)//2
    old = errors[:,:32].min(axis=1)
    new = errors[:,32:].min(axis=1)
    features = np.stack([old/counts, new/counts, (old-new)/counts,
                         counts/16, (errors[:,:32]==old[:,None]).mean(axis=1)], axis=1)
    return features, (target>=32).astype(float), old, new

def run(seed):
    rng = np.random.default_rng(seed)
    X,y,_,_ = dataset(rng, 12000)
    T,t,old,new = dataset(rng, 5000)
    W = rng.normal(0,.2,(5,24))
    b = np.zeros(24)
    v = rng.normal(0,.2,24)
    c = np.zeros(1)
    for step in range(1200):
        idx = rng.integers(len(X), size=256)
        h = np.tanh(X[idx]@W+b)
        z = np.clip(h@v+c, -40, 40)
        e = (1/(1+np.exp(-z))-y[idx])/len(idx)
        dh = e[:,None]*v*(1-h*h)
        dW,db,dv,dc = X[idx].T@dh, dh.sum(axis=0), h.T@e, e.sum()
        W -= .05*dW
        b -= .05*db
        v -= .05*dv
        c -= .05*dc
    prob = 1/(1+np.exp(-np.clip(np.tanh(T@W+b)@v+c,-40,40)))
    def metrics(pred):
        return dict(false_alarm=float(pred[t==0].mean()),
                    detection=float(pred[t==1].mean()),
                    accuracy=float((pred==t).mean()))
    return dict(neural=metrics(prob>=.5), threshold=metrics(old>=2))

if __name__ == '__main__':
    runs = [run(s) for s in range(5)]
    result = dict(seeds=runs, means={method:{k:float(np.mean([r[method][k] for r in runs]))
                 for k in runs[0][method]} for method in runs[0]},
                 note="Random tasks from same fixed grammar; neural gate uses symbolic fit errors including expanded family.")
    with open('native_cognition_129_results.json','w') as f:
        json.dump(result,f,indent=2)
    print(json.dumps(result['means'],indent=2))
