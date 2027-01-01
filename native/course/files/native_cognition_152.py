"""Python 3 + NumPy. Pair supervision on synthetic objects, then online clustering."""
import numpy as np
import json

def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)

def pairs(r,n,s):
    same=r.random(n)<.5
    f=[]
    for _ in range(2):
        z=unit(r.normal(size=(n,32)))
        w=np.where(same[:,None],z,unit(r.normal(size=z.shape)))
        f.append((unit(z+s*r.normal(size=z.shape))*unit(w+s*r.normal(size=z.shape))).sum(1))
    return np.column_stack(f),same

def train(seed):
    r=np.random.default_rng(seed)
    X,y=pairs(r,30000,r.choice([.08,.16],(30000,1)))
    W=r.normal(0,.3,(2,16))
    b=np.zeros(16)
    v=r.normal(0,.2,16)
    c=0.
    for _ in range(1500):
        i=r.integers(len(y),size=256)
        h=np.tanh(X[i]@W+b)
        e=(1/(1+np.exp(-(h@v+c)))-y[i])/256
        g=e[:,None]*v*(1-h*h)
        W-=.1*X[i].T@g
        b-=.1*g.sum(0)
        v-=.1*h.T@e
        c-=.1*e.sum()
    grid=np.arange(.2,.81,.005)
    avg=X.mean(1)
    cut=min(grid,key=lambda t:31*np.sum((avg>=t)&~y)+np.sum((avg<t)&y))
    return (lambda x:np.tanh(x@W+b)@v+c),float(cut)

def test(seed,s,net,cut):
    r=np.random.default_rng(10000+seed)
    centers=unit(r.normal(size=(40,32)))
    order=r.permutation(32)
    nxt=np.empty(32,int)
    nxt[order]=np.roll(order,-1)
    def obs(ids):
        return unit(centers[ids]+s*r.normal(size=centers[ids].shape))
    ix=np.concatenate([r.permutation(32) for _ in range(8)])
    A,B=obs(ix),obs(nxt[ix])
    ids=np.repeat(np.arange(40),8)
    Q=obs(ids)
    F,y=pairs(r,3000,s)
    out={}
    for mode,score in [('single',lambda f:f[:,0]-.55),
                       ('joint',lambda f:f.mean(1)-.55),
                       ('calibrated',lambda f:f.mean(1)-cut),
                       ('net',lambda f:net(f)-np.log(31))]:
        C=np.zeros_like(A)
        D=np.zeros_like(A)
        k=0
        for a,b in zip(A,B):
            if k:
                z=score(np.column_stack([unit(C[:k])@a,unit(D[:k])@b]))
            j=int(z.argmax()) if k and z.max()>=0 else k
            k+=int(j==k)
            C[j]+=a
            D[j]+=b
        C=unit(C[:k])
        # At query time only the initial noisy observation is available.
        step=(unit(D[:k])@C.T).argmax(1)
        sim=Q@C.T
        accept=sim.max(1)>=.55
        h=sim[:256].argmax(1)
        decode=(C@centers[:32].T).argmax(1)
        truth=ids[:256]
        row=dict(count=k,unknown=float((~accept[256:]).mean()),
                 pair=float(((score(F)>=0)==y).mean()))
        for t in range(9):
            if t in (0,1,8):
                row[str(t)]=float((accept[:256] & (decode[h]==truth)).mean())
            h=step[h]
            truth=nxt[truth]
        out[mode]=row
    return out

if __name__=='__main__':
    data={}
    cuts=[]
    for i in range(5):
        net,cut=train(i)
        cuts.append(cut)
        for s in (.08,.16,.24):
            data.setdefault(str(s),[]).extend(test(6*i+j,s,net,cut) for j in range(6))
    means={s:{m:{k:float(np.mean([a[m][k] for a in rows])) for k in rows[0][m]}
              for m in rows[0]} for s,rows in data.items()}
    print(means)
    with open('native_cognition_152_results.json','w') as f:
        json.dump(dict(means=means,runs=data,cuts=cuts),f,indent=2)
