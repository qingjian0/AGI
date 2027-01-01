import numpy as np
from collections import Counter

def features(x, kind):
    x=np.asarray(x)
    return {'constant':lambda:np.ones((len(x),1)), 'linear':lambda:np.stack([np.ones_like(x),x],1), 'quadratic':lambda:np.stack([np.ones_like(x),x,x*x],1), 'cubic':lambda:np.stack([np.ones_like(x),x,x*x,x**3],1), 'sine':lambda:np.stack([np.ones_like(x),np.sin(x)],1)}[kind]()

kinds=['constant','linear','quadratic','cubic','sine']
counts=Counter(); errors={k:[] for k in kinds+['random']}
for seed in range(20):
    rng=np.random.default_rng(seed)
    x=np.linspace(-2,2,32); test=np.linspace(3,5,64)
    for truth in errors:
        if truth=='random':
            y=rng.normal(size=len(x)); target=rng.normal(size=len(test))
        else:
            a=rng.choice([-3.,-2.,1.,2.,3.],features(x,truth).shape[1]); y=features(x,truth)@a; target=features(test,truth)@a
        candidates=[]
        for k in kinds:
            A=features(x,k); w=np.linalg.lstsq(A,y,rcond=None)[0]; mse=np.mean((A@w-y)**2)
            score=len(x)*np.log(max(mse,1e-10))+len(w)*np.log(len(x))
            candidates.append((score,k,w,mse))
        _,k,w,mse=min(candidates,key=lambda z:z[0])
        if mse>1e-8: k='unresolved'; pred=np.full(len(test),y.mean())
        else: pred=features(test,k)@w
        counts[truth,k]+=1; errors[truth].append(np.mean((pred-target)**2))
for truth in errors:
    print(truth, {k:v for (t,k),v in counts.items() if t==truth}, 'OOD MSE',np.mean(errors[truth]))
