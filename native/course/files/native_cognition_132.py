"""Bounded replay memory, updated after each task."""
import json
import numpy as np
from native_cognition_131 import bits, pairs

def run(seed, capacity=12):
    rng = np.random.default_rng(seed)
    order = rng.permutation(6)
    X = [np.concatenate([bits*2-1,np.tile(np.eye(6)[t],(16,1))],axis=1)
         for t in range(6)]
    Y = [(bits[:,pairs[p][0]]*bits[:,pairs[p][1]]) ^
         bits[:,(pairs[p][1]+1)%4] for p in order]
    out = {}
    for method in ('none','reservoir','balanced','error'):
        r = np.random.default_rng(seed+100)
        W = r.normal(0,.2,(10,64))
        b = np.zeros(64)
        v = r.normal(0,.2,64)
        c = 0.
        buf = []
        count = 0
        history = []
        for task in range(6):
            for _ in range(500):
                ix = r.integers(16,size=32)
                xx, yy = X[task][ix], Y[task][ix]
                if buf:
                    sample = [buf[i] for i in r.integers(len(buf),size=32)]
                    xx = np.concatenate([xx,np.stack([X[t][i] for t,i in sample])])
                    yy = np.concatenate([yy,np.array([Y[t][i] for t,i in sample])])
                h = np.tanh(xx@W+b)
                p = 1/(1+np.exp(-np.clip(h@v+c,-40,40)))
                e = (p-yy)/len(yy)
                dh = e[:,None]*v*(1-h*h)
                dW,db,dv,dc = xx.T@dh,dh.sum(0),h.T@e,e.sum()
                W -= .08*dW
                b -= .08*db
                v -= .08*dv
                c -= .08*dc
            history.append([float(np.mean(((np.tanh(X[t]@W+b)@v+c)>=0)==Y[t]))
                            for t in range(task+1)])
            incoming = [(task,i) for i in range(16)]
            if method == 'reservoir':
                for item in incoming:
                    count += 1
                    if len(buf)<capacity:
                        buf.append(item)
                    else:
                        j = int(r.integers(count))
                        if j<capacity:
                            buf[j] = item
            elif method == 'balanced':
                candidates = buf+incoming
                groups = [[z for z in candidates if z[0]==t] for t in range(task+1)]
                buf = []
                while len(buf)<capacity and any(groups):
                    for g in groups:
                        if g and len(buf)<capacity:
                            buf.append(g.pop(int(r.integers(len(g)))))
            elif method == 'error':
                candidates = buf+incoming
                def loss(z):
                    t,i = z
                    logit = np.tanh(X[t][i]@W+b)@v+c
                    return float(np.logaddexp(0,logit)-Y[t][i]*logit)
                buf = sorted(candidates,key=loss,reverse=True)[:capacity]
        out[method] = dict(final=float(np.mean(history[-1])),
            forgetting=float(np.mean([max(row[t] for row in history[t:])-history[-1][t]
                                      for t in range(5)])),history=history)
    return out

if __name__ == '__main__':
    runs = [run(s) for s in range(5)]
    means = {m:{k:float(np.mean([r[m][k] for r in runs])) for k in ('final','forgetting')}
             for m in runs[0]}
    with open('native_cognition_132_results.json','w') as f:
        json.dump(dict(capacity=12,means=means,runs=runs),f,indent=2)
    print(json.dumps(means,indent=2))
