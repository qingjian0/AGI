"""Goal-dependent classification. Python 3 and NumPy."""
import json
import numpy as np

X=(np.arange(64)[:,None]>>np.arange(6))&1
a,b,c,d,e,f=X.T
Y=np.stack([a^b,c&d,e|f],axis=1)
train=X.sum(1)%2==0
test=~train
assert train.sum()==test.sum()==32

def mlp(x,y,seed):
    rng=np.random.default_rng(seed)
    w=rng.normal(0,.25,(x.shape[1],32))
    b=np.zeros(32)
    v=rng.normal(0,.25,(32,y.shape[1]))
    c=np.zeros(y.shape[1])
    for _ in range(1500):
        h=np.tanh(x@w+b)
        err=(1/(1+np.exp(-np.clip(h@v+c,-40,40)))-y)/len(x)
        g=err@v.T*(1-h*h)
        w-=.15*x.T@g
        b-=.15*g.sum(0)
        v-=.15*h.T@err
        c-=.15*err.sum(0)
    return lambda z: (np.tanh(z@w+b)@v+c>=0).astype(int)

def metrics(p,mask):
    ok=p[mask]==Y[mask]
    return dict(per_goal=ok.mean(0).tolist(),accuracy=float(ok.mean()),
                all_goals=float(ok.all(1).mean()))

def run(seed):
    x=X*2.-1
    goals=np.tile(np.eye(3),(64,1))
    z=np.column_stack([np.repeat(x,3,0),goals])
    m=train.repeat(3)
    single=mlp(x[train],Y[train].mean(1,keepdims=True),seed)
    multi=mlp(x[train],Y[train],seed)
    conditional=mlp(z[m],Y.reshape(-1,1)[m],seed)
    # Supplied relevant pair per goal. Infer success from a binary action reward.
    table=np.full((3,4),-1)
    rng=np.random.default_rng(seed)
    code=X[:,::2]+2*X[:,1::2]
    for i in rng.permutation(np.flatnonzero(train)):
        for j in range(3):
            action=int(rng.integers(2))
            reward=int(action==Y[i,j])
            table[j,code[i,j]]=action if reward else 1-action
    assert (table>=0).all()
    preds=dict(single=single(x).repeat(3,1),multi=multi(x),
               conditional=conditional(z).reshape(-1,3),
               feedback=table[np.arange(3),code],
               # Explicit goal routing and supplied operators: positive control.
               oracle=np.stack([np.bitwise_xor(a,b),np.minimum(c,d),np.maximum(e,f)],1))
    return {k:dict(train=metrics(p,train),test=metrics(p,test)) for k,p in preds.items()}

if __name__=='__main__':
    runs=[run(s) for s in range(10)]
    means={k:{split:{q:np.mean([r[k][split][q] for r in runs],0).tolist()
              for q in runs[0][k][split]} for split in ('train','test')} for k in runs[0]}
    print(means)
    print('goal blind ceiling',np.maximum(Y[test].sum(1),3-Y[test].sum(1)).mean()/3)
    with open('native_cognition_153_results.json','w') as file:
        json.dump(dict(means=means,runs=runs,seeds=list(range(10))),file,indent=2)
