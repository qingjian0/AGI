"""Learn replay priorities from past episodes of next-task interference."""
import json
import numpy as np
from native_cognition_131 import bits, pairs

def episode(seed):
    r = np.random.default_rng(seed)
    order = r.permutation(6)
    X = [np.concatenate([bits*2-1,np.tile(np.eye(6)[t],(16,1))],axis=1) for t in range(6)]
    Y = [(bits[:,pairs[p][0]]*bits[:,pairs[p][1]]) ^
         bits[:,(pairs[p][1]+1)%4] for p in order]
    return r,X,Y

def init(r):
    return [r.normal(0,.2,(10,64)),np.zeros(64),r.normal(0,.2,64),np.array(0.)]

def features(params,x,y):
    W,b,v,c = params
    h = np.tanh(x@W+b)
    z = h@v+c
    loss = np.logaddexp(0,z)-y*z
    grad = np.linalg.norm((1-h*h)*v,axis=1)
    return np.stack([loss,np.abs(z),grad,h.mean(1)],axis=1)

def update(params,x,y):
    W,b,v,c = params
    h = np.tanh(x@W+b)
    e = (1/(1+np.exp(-np.clip(h@v+c,-40,40)))-y)/len(y)
    dh = e[:,None]*v*(1-h*h)
    W -= .08*x.T@dh
    b -= .08*dh.sum(0)
    v -= .08*h.T@e
    c[...] -= .08*e.sum()

def losses(params,x,y):
    W,b,v,c = params
    z = np.tanh(x@W+b)@v+c
    return np.logaddexp(0,z)-y*z

def training_data():
    F, D = [], []
    for seed in range(40):
        r,X,Y = episode(1000+seed)
        p = init(r)
        for t in range(6):
            for _ in range(150):
                ix = r.integers(16,size=32)
                update(p,X[t][ix],Y[t][ix])
            if t == 5:
                break
            f = features(p,X[t],Y[t])
            before = losses(p,X[t],Y[t])
            for _ in range(100):
                ix = r.integers(16,size=32)
                update(p,X[t+1][ix],Y[t+1][ix])
            F.extend(f)
            D.extend(losses(p,X[t],Y[t])-before)
    return np.array(F),np.array(D)

def train_selector():
    X,y = training_data()
    mean, std = X.mean(0), X.std(0)+1e-6
    X = (X-mean)/std
    r = np.random.default_rng(42)
    W = r.normal(0,.1,(4,24))
    b = np.zeros(24)
    v = r.normal(0,.1,24)
    c = 0.
    for _ in range(2000):
        ix = r.integers(len(X),size=128)
        h = np.tanh(X[ix]@W+b)
        e = (h@v+c-y[ix])/len(ix)
        dh = e[:,None]*v*(1-h*h)
        dW,db,dv,dc = X[ix].T@dh,dh.sum(0),h.T@e,e.sum()
        W -= .01*dW
        b -= .01*db
        v -= .01*dv
        c -= .01*dc
    def score(f):
        return np.tanh(((f-mean)/std)@W+b)@v+c
    return score

def evaluate(seed,score):
    result = {}
    for method in ('reservoir','loss','learned'):
        r,X,Y = episode(seed)
        p = init(r)
        buf, count, hist = [], 0, []
        for t in range(6):
            for _ in range(500):
                ix = r.integers(16,size=32)
                xx, yy = X[t][ix],Y[t][ix]
                if buf:
                    batch = [buf[i] for i in r.integers(len(buf),size=32)]
                    xx = np.concatenate([xx,np.stack([X[a][i] for a,i in batch])])
                    yy = np.concatenate([yy,np.array([Y[a][i] for a,i in batch])])
                update(p,xx,yy)
            hist.append([float(np.mean((np.tanh(X[a]@p[0]+p[1])@p[2]+p[3]>=0)==Y[a]))
                         for a in range(t+1)])
            incoming = [(t,i) for i in range(16)]
            if method == 'reservoir':
                for item in incoming:
                    count += 1
                    if len(buf)<12:
                        buf.append(item)
                    else:
                        j = int(r.integers(count))
                        if j<12:
                            buf[j] = item
            else:
                candidates = buf+incoming
                xx = np.stack([X[a][i] for a,i in candidates])
                yy = np.array([Y[a][i] for a,i in candidates])
                priority = losses(p,xx,yy) if method=='loss' else score(features(p,xx,yy))
                buf = [candidates[i] for i in np.argsort(-priority,kind='stable')[:12]]
        result[method] = dict(final=float(np.mean(hist[-1])),
            forgetting=float(np.mean([max(row[t] for row in hist[t:])-hist[-1][t]
                                       for t in range(5)])), history=hist)
    return result

if __name__ == '__main__':
    score = train_selector()
    runs = [evaluate(2000+s,score) for s in range(5)]
    means = {m:{k:float(np.mean([r[m][k] for r in runs]))
                for k in ('final','forgetting')} for m in runs[0]}
    with open('native_cognition_133_results.json','w') as f:
        json.dump(dict(means=means,runs=runs),f,indent=2)
    print(json.dumps(means,indent=2))
