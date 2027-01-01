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
    # Fingerprint from the 12 demonstrations only: nearest affine parity per output bit.
    def fingerprint(x,y):
        a=pop[np.frombuffer(x,np.uint8)[:,None]&np.arange(256)]%2
        z=np.unpackbits(np.frombuffer(x.translate(y),np.uint8)[:,None],axis=1)
        err=(a[:,:,None]!=z[:,None,:]).sum(0)
        mask=np.minimum(err,12-err).argmin(0)
        return np.r_[np.unpackbits(mask.astype(np.uint8)),err[mask,np.arange(8)]>6]
    F=np.array([fingerprint(x,y) for _,y,x in more+cases],float)
    # Hold out whole target functions for fitting stopping thresholds.
    hold=set(r.sample(sorted({y for _,y,_ in more}),200))
    tr=np.array([i for i,(_,y,_) in enumerate(more) if y not in hold])
    va=np.array([i for i,(_,y,_) in enumerate(more) if y in hold])
    te=np.arange(n,len(H)); save={'macro':macro}
    def edges(lib,actions):
        return [(lib[j//len(actions)][0],actions[j%len(actions)]) for j in range(15000)]
    edges0,edges1=edges(libs[0],atoms),edges(libs[1],[macro]+atoms)
    stages=[0,100,500]
    for b,ref in [(6000,1),(15000,0)]:
        scores=[];costs=[];plain=[]
        for p in stages:
            D=F if not p else np.column_stack([F,X[:,[i+j for i in (0,10) for j in range(p//100)]]])
            D=np.column_stack([np.ones(len(D)),D])
            shared=len(set(edges0[:p])&set(edges1[:p]))
            c=H+p-shared
            # Both prefixes are paid once. Hits in a prefix end probing.
            for i in [1,0]:
                early=H[:,i]<=p
                c[early]=(H[early,i]+i*p)[:,None]
            costs.append(c)
            plain.append(np.where((H.min(1)<=p)[:,None],c,H+p))
            mu=D[tr].mean(0);mu[0]=0
            sd=D[tr].std(0);sd[sd<.01]=1
            D=(D-mu)/sd
            W=np.linalg.solve(D[tr].T@D[tr]+100*np.eye(D.shape[1]),D[tr].T@(c[tr]<=b))
            scores.append(D@W)
            save[f'b{b}_p{p}']=np.vstack([mu,sd,W.T])
        s=np.array(scores);costs=np.array(costs);plain=np.array(plain)
        def evaluate(stage,mode,idx):
            pick=s[stage,idx].argmax(1)
            if mode=='fixed':pick[:]=ref
            c=(plain if mode=='no_share' else costs)[stage,idx,pick]
            ok=c<=b;old=H[idx,ref]<=b
            return np.column_stack([ok,np.minimum(c,b),ok&~old,old&~ok,stage>0,stage==2,pick])
        margin=abs(s[:,:,0]-s[:,:,1])
        def plan(a,d):
            return (margin[0]<a).astype(int)*(1+(margin[1]<d).astype(int))
        grid=[0,.05,.1,.2,.4,2]
        def utility(pair):
            t=evaluate(plan(*pair)[va],'gate',va)
            return t[:,0].mean()-.01*t[:,1].mean()/b
        pair=max([(a,d) for a in grid for d in grid],key=utility)
        save[str(b)]=pair
        stage=plan(*pair)[te]
        for mode,st in [('fixed',0),('direct',0),('optional',(margin[0,te]<.1).astype(int)*2),('progressive',plan(.2,.1)[te]),('learned',stage),('no_share',stage),('full',2),('full_unshared',2)]:
            stat=evaluate(np.broadcast_to(st,len(te)),'no_share' if mode=='full_unshared' else mode,te)
            for group in ['all',*tests]:
                out[f'{b}_{mode}_{group}']=stat[[group=='all' or g==group for g,_,_ in cases]].mean(0).tolist()
        # Paired success differences. Fit only on training targets.
        rng=np.random.default_rng(seed+197)
        mu=F[tr].mean(0);sd=F[tr].std(0);sd[sd<.01]=1
        D=np.c_[np.ones(len(F)),(F-mu)/sd]
        delta=(H[:,1-ref]<=b).astype(float)-(H[:,ref]<=b)
        def fit(j,y):
            return np.linalg.solve(D[j].T@D[j]+100*np.eye(D.shape[1]),D[j].T@y[j])
        weights=np.array([fit(rng.choice(tr,len(tr)),delta) for _ in range(32)])
        vals=D@weights.T
        avg=vals.mean(1);spread=vals.std(1)
        cautious=avg-2*spread
        penalized=fit(tr,delta-(delta<0))
        groups=np.array([g for g,_,_ in more+cases])
        def score(t):
            gain=(cautious[va]>t)*delta[va]
            return gain.sum() if all(gain[groups[va]==g].sum()>=0 for g in tests) else -1
        cut=max([np.inf,.4,.2,.1,.05,0,-.05,-.1],key=score)
        save.update({f'weights{b}':weights,f'penalty{b}':penalized,f'cut{b}':cut,'mean':mu,'scale':sd})
        for mode,signal in [('paired',avg),('uncertain',cautious),('penalty',D@penalized),('calibrated',cautious-cut)]:
            pick=np.where(signal[te]>0,1-ref,ref)
            c=H[te,pick];ok=c<=b;old=H[te,ref]<=b
            stat=np.column_stack([ok,np.minimum(c,b),ok&~old,old&~ok,np.zeros((len(te),2)),pick])
            for g in ['all',*tests]:
                out[f'{b}_{mode}_{g}']=stat[(groups[te]==g)|(g=='all')].mean(0).tolist()
    if seed==0:np.savez('native_cognition_197_seed0.npz',**save)
    return out
raw=[run(i) for i in range(10)]
import numpy as np
mean={k:np.mean([s[k] for s in raw],0).tolist() for k in raw[0]}
for b in [6000,15000]:
 for m in ['fixed','learned','direct','paired','uncertain','penalty','calibrated']:
    rows=[mean[f'{b}_{m}_{g}'] for g in ['all','related','uniform','unrelated']]
    print(b,m,*[round(100*v[0],2) for v in rows],round(rows[0][1]),*[round(rows[0][i]*3600) for i in [2,3]],*[round(rows[3][i]*1200) for i in [2,3]])
with open('native_cognition_197_results.json','w') as f:json.dump(dict(columns=['exact','cost','rescued','lost','probe','deep','reuse'],mean=mean,raw=raw),f,indent=2)
