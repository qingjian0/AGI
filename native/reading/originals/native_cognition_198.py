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
    from sklearn.tree import DecisionTreeRegressor,export_text
    # One primitive substitution, retain novel functions of shortest depth 8.
    programs={y:p for y,p in pool if len(p)==8}
    unused=set(programs)-excluded-{y for _,y,_ in more}
    rng=random.Random(seed+198)
    altF=np.array([fingerprint(bytes(rng.sample(range(256),12)),y) for _,y,_ in cases])
    for b,ref in [(6000,1),(15000,0)]:
        def gain(h):return (h[:,1-ref]<=b).astype(int)-(h[:,ref]<=b)
        d=gain(H)
        tree=DecisionTreeRegressor(max_depth=5,min_samples_leaf=25,random_state=seed).fit(F[tr],d[tr])
        leaves=tree.apply(F)
        active=set(leaves[tr][tree.predict(F[tr])>0])
        candidates=set()
        for j in tr:
            if d[j]!=1 or leaves[j] not in active:continue
            p=programs[more[j][1]]
            for k in range(8):
                for op in range(4):
                    y=table(p[:k]+(op,)+p[k+1:])
                    if y in unused:candidates.add(y)
        def audit(ys):
            if not ys:return set(),set(),[0,0,0]
            f=np.array([fingerprint(bytes(rng.sample(range(256),12)),y) for y in ys])
            l=tree.apply(f)
            z=gain(np.array([[m.get(y,15001) for m in idx] for y in ys]))
            bad=set(l[z<0])&active
            net={i for i in active if z[l==i].sum()>0}
            return bad,net,[len(ys),int(((z<0)&np.isin(l,list(active))).sum()),len(bad)]
        bad,net,audit1=audit(sorted(candidates))
        random_bad,random_net,audit2=audit(rng.sample(sorted(unused),len(candidates)))
        validated={i for i in active if d[va][leaves[va]==i].sum()>0}
        out[f'{b}_audit']=audit1+audit2+[len(active)]
        save[str(b)]=dict(tree=export_text(tree),nodes=tree.tree_.children_left.tolist(),right=tree.tree_.children_right.tolist(),features=tree.tree_.feature.tolist(),active=sorted(map(int,active)),counterexamples=sorted(map(int,bad)),net=sorted(map(int,net)))
        for mode,allow in [('fixed',set()),('tree',active),('validated',validated),('veto',active-bad),('local',net),('random',random_net),('both',net&validated)]:
            change=np.isin(leaves[te],list(allow))
            flip=change!=np.isin(tree.apply(altF),list(allow))
            c=H[te,np.where(change,1-ref,ref)]
            old=H[te,ref]<=b;ok=c<=b
            stat=np.column_stack([ok,np.minimum(c,b),ok&~old,old&~ok,change,flip])
            for g in ['all',*tests]:
                out[f'{b}_{mode}_{g}']=stat[[g=='all' or group==g for group,_,_ in cases]].mean(0).tolist()
    return out,save
raw,rules=zip(*(run(i) for i in range(10)))
import numpy as np
mean={k:np.mean([s[k] for s in raw],0).tolist() for k in raw[0]}
for b in [6000,15000]:
 print(mean[f'{b}_audit'])
 for m in ['fixed','tree','validated','veto','local','random','both']:
    rows=[mean[f'{b}_{m}_{g}'] for g in ['all','related','uniform','unrelated']]
    print(b,m,*[round(100*v[0],2) for v in rows],*[round(rows[0][i]*3600) for i in [2,3,4,5]])
with open('native_cognition_198_results.json','w') as f:json.dump(dict(columns=['exact','cost','rescued','lost','switch','decision_flip'],audit=['local_n','local_harm','local_bad_leaves','random_n','random_harm','random_bad_leaves','active'],mean=mean,raw=raw,rules=rules),f,indent=2)
