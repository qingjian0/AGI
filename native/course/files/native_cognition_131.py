"""Continual learning with a task ID and replay of previous examples."""
import itertools
import json
import numpy as np

bits = (np.arange(16)[:,None] >> np.arange(4)) & 1
pairs = list(itertools.combinations(range(4),2))

def run(seed):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(pairs))
    xs, ys = [], []
    for task, pair in enumerate(order):
        i,j = pairs[pair]
        # Separate task IDs let the same input have different labels.
        xs.append(np.concatenate([bits*2-1,np.tile(np.eye(6)[task],(16,1))],axis=1))
        ys.append((bits[:,i]*bits[:,j]) ^ bits[:,(j+1)%4])
    results = {}
    for method in ('sequential','replay'):
        init = np.random.default_rng(seed+100)
        W = init.normal(0,.2,(10,64))
        b = np.zeros(64)
        v = init.normal(0,.2,64)
        c = 0.
        history = []
        for task in range(6):
            for step in range(500):
                indices = rng.integers(16,size=32)
                xx, yy = xs[task][indices], ys[task][indices]
                if method == 'replay' and task:
                    past = rng.integers(task,size=32)
                    ix = rng.integers(16,size=32)
                    xx = np.concatenate([xx,np.stack([xs[t][i] for t,i in zip(past,ix)])])
                    yy = np.concatenate([yy,np.array([ys[t][i] for t,i in zip(past,ix)])])
                h = np.tanh(xx@W+b)
                p = 1/(1+np.exp(-np.clip(h@v+c,-40,40)))
                e = (p-yy)/len(yy)
                dh = e[:,None]*v*(1-h*h)
                dW,db,dv,dc = xx.T@dh,dh.sum(0),h.T@e,e.sum()
                W -= .08*dW
                b -= .08*db
                v -= .08*dv
                c -= .08*dc
            acc = [float(np.mean(((np.tanh(xs[t]@W+b)@v+c)>=0)==ys[t]))
                   for t in range(task+1)]
            history.append(acc)
        results[method] = dict(history=history, final_mean=float(np.mean(history[-1])),
            forgetting=float(np.mean([max(row[t] for row in history[t:])-history[-1][t]
                                       for t in range(5)])))
    return results

if __name__ == '__main__':
    runs = [run(s) for s in range(5)]
    means = {m:{k:float(np.mean([r[m][k] for r in runs]))
                for k in ('final_mean','forgetting')} for m in runs[0]}
    with open('native_cognition_131_results.json','w') as f:
        json.dump(dict(means=means,runs=runs),f,indent=2)
    print(json.dumps(means,indent=2))
