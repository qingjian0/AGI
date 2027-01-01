"""Python 3 standard library. Byte program induction and macro transfer."""
import random,json,statistics,collections
ops=[lambda x:(2*x%256)+(x>>7),lambda x:x^1,lambda x:x^(x>>1),lambda x:((x&85)<<1)|((x&170)>>1)]
def table(p):
    a=bytes(range(256))
    for i in p:a=a.translate(base[i])
    return a
base=[bytes(map(f,range(256))) for f in ops]
atoms=[(i,) for i in range(4)]
def library(actions,limit):
    seen={table(()):0}
    paths=[(table(()),())]
    trans=[(p,table(p)) for p in actions]
    count=0
    for x,s in paths:
        for p,t in trans:
            count+=1
            y=x.translate(t)
            if y not in seen:
                seen[y]=count
                paths.append((y,s+p))
            if count==limit:return [(y,seen[y]) for y,s in paths],count
    return [(y,seen[y]) for y,s in paths],count
def makepool():
    paths={table(()):()}
    for depth in range(8):
        for y,p in list(paths.items()):
            if len(p)==depth:
                for i,t in enumerate(base):paths.setdefault(y.translate(t),p+(i,))
    return list(paths.items())
pool=makepool()
def chunks(p):return [p[i:i+3] for i in range(len(p)-2)]
def run(seed):
    r=random.Random(seed)
    # Task generator biases training and related tests toward one hidden motif.
    motif=r.choice(sorted(set(c for _,p in pool if len(p)==5 for c in chunks(p))))
    train=r.sample([p for _,p in pool if len(p) in (5,6) and motif in chunks(p)],24)
    counts=collections.Counter(c for p in train for c in chunks(p))
    macro=counts.most_common(1)[0][0]
    alt=r.choice(sorted({p for _,p in pool if len(p)==3}-{macro}))
    tests={}
    for group in ['related','uniform','unrelated']:
        population=[y for y,p in pool if len(p)==8 and (group=='uniform' or (motif in chunks(p))==(group=='related'))]
        tests[group]=[(y,bytes(r.sample(range(256),12))) for y in r.sample(population,120)]
    out={}
    libs=[library(actions,15000)[0] for actions in [atoms,[macro]+atoms]]
    import numpy as np
    block=500
    cases=[(g,y,x) for g,L in tests.items() for y,x in L]
    r.shuffle(cases)
    pop=np.array([i.bit_count() for i in range(256)],dtype=np.uint8)
    def prepare(lib):
        y,c=zip(*lib)
        return np.frombuffer(b''.join(y),dtype=np.uint8).reshape(-1,256).T.copy(),np.array(c),y
    data=list(map(prepare,libs))
    excluded={y for _,y,_ in cases}
    more=[]
    for group in tests:
        popset=[y for y,p in pool if len(p)==8 and y not in excluded and (group=='uniform' or (motif in chunks(p))==(group=='related'))]
        more.extend((group,y,bytes(r.sample(range(256),12))) for y in r.choices(popset,k=500))
    idx=list(map(dict,libs))
    feats=[];hits=[]
    for group,target,x in more+cases:
        z=np.frombuffer(x.translate(target),dtype=np.uint8)
        f=[]
        for a,c,y in data:
            m=c.searchsorted(501)
            err=pop[a[list(x),:m]^z[:,None]].sum(0)
            f.extend(np.minimum.accumulate(err)[c.searchsorted([101,201,301,401,501])-1])
            f.extend(np.sort(err)[1:6])
            if target in excluded:
                full=pop[a[list(x)]^z[:,None]].sum(0)
                assert full.min()>0 or y[full.argmin()]==target
        feats.append(f)
        hits.append([l.get(target,15001) for l in idx])
    X=np.array(feats,float);H=np.array(hits)
    n=len(more)
    eligible=np.flatnonzero(H[:n].min(1)>500)
    mu=X[:n].mean(0);sd=X[:n].std(0)+1e-6
    A=(X-mu)/sd
    Y=np.column_stack([H<=5500,H<=14500]).astype(float)
    rng=np.random.default_rng(seed+195)
    W=rng.normal(0,.2,(20,32));bias=np.zeros(32)
    V=rng.normal(0,.15,(32,4));offset=np.zeros(4)
    for t in range(1200):
        j=rng.choice(eligible,96)
        h=np.tanh(A[j]@W+bias)
        delta=(1/(1+np.exp(-(h@V+offset)))-Y[j])/len(j)
        d=(delta@V.T)*(1-h*h)
        W-=.08*A[j].T@d;bias-=.08*d.sum(0)
        V-=.08*h.T@delta;offset-=.08*delta.sum(0)
    if seed==0:np.savez('native_cognition_195_seed0.npz',W=W,bias=bias,V=V,offset=offset,mu=mu,sd=sd,macro=macro)
    pred=np.tanh(A[n:]@W+bias)@V+offset
    for j,(group,_,_) in enumerate(cases):
        for l,b in enumerate((6000,15000)):
            ref=1-l
            h=H[n+j]
            old=h[ref]<=b
            e=X[n+j,[4,14]]
            for mode,i in [('fixed',ref),('probe',int(e.argmin()) if e[0]!=e[1] else ref),('paid_fixed',ref),('network',int(pred[j,l*2:l*2+2].argmax())),('oracle',int(h.argmin()))]:
                cost=int(h[i])+(0 if mode=='fixed' else 500)
                if mode!="fixed" and h.min()<=500:i=int(h.argmin());cost=int(h[i])+500*i
                ok=cost<=b
                for g in [group,'all']:
                    out.setdefault(f'{b}_{mode}_{g}',[]).append([int(ok),min(cost,b),int(ok and not old),int(old and not ok),i])
    return {k:list(map(statistics.mean,zip(*v))) for k,v in out.items()}
raw=[run(s) for s in range(10)]
mean={k:list(map(statistics.mean,zip(*(r[k] for r in raw)))) for k in raw[0]}
for k,v in sorted(mean.items()):
    if k.endswith('all'):print(k,round(v[0]*100,2),round(v[2]*3600),round(v[3]*3600),round(v[4],3))
with open('native_cognition_195_results.json','w') as f:json.dump(dict(columns=['exact','cost','rescued','lost','reuse_rate'],mean=mean,raw=raw),f,indent=2)
