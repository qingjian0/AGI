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
    history=collections.defaultdict(lambda:[[1,2],[1,2]])
    for group,target,x in cases:
        z=x.translate(target)
        curves=[];hits=[]
        for a,c,y in data:
            err=pop[a[list(x)]^np.frombuffer(z,dtype=np.uint8)[:,None]].sum(0,dtype=np.int16)
            curves.append(np.minimum.accumulate(err)[np.searchsorted(c,np.arange(1,31)*block,'right')-1])
            j=err.argmin()
            assert err[j]!=0 or y[j]==target
            hits.append((int(c[j]),y[j]==target) if err[j]==0 else (15001,False))
        for b in (6000,15000):
            ref=int(b==6000)
            old=hits[ref][0]<=b and hits[ref][1]
            for mode in ['base','reuse','probe','dynamic','stall','fallback','online']:
                n=[0,0];best=[97,97];last=None;stale=changes=0
                for t in range(b//block):
                    if mode in ['base','reuse']:i=int(mode=='reuse')
                    elif mode=='fallback':i=int(t<2)
                    elif mode=='stall':i=1 if last is None else (1-last if stale>=3 else last)
                    elif t<2:i=t
                    elif mode=='probe':i=int(best[1]<best[0]) if best[1]!=best[0] else ref
                    elif mode=='dynamic':
                        i=1-last if stale>=3 else (int(best[1]<best[0]) if best[1]!=best[0] else last)
                    elif t==2:
                        key=(b,int(np.sign(best[1]-best[0])))
                        h=history[key]
                        i=r.randrange(2) if r.random()<.1 else max([ref,1-ref],key=lambda a:h[a][0]/h[a][1])
                    else:i=last
                    if last!=i:
                        changes+=int(last is not None);stale=0
                    last=i
                    cost,ok=hits[i]
                    if cost<=(n[i]+1)*block:
                        used=t*block+cost-n[i]*block
                        break
                    e=curves[i][n[i]]
                    stale=0 if e<best[i] else stale+1
                    best[i]=e;n[i]+=1
                else:used=b;ok=False
                if mode=='online' and t>=2:
                    h[i][0]+=int(cost<=n[i]*block+block and sum(n)==t);h[i][1]+=1
                out.setdefault(f'{b}_{mode}_{group}',[]).append([int(ok),used,changes,int(ok and not old),int(old and not ok)])
    return {k:list(map(statistics.mean,zip(*v))) for k,v in out.items()}
raw=[run(i) for i in range(10)]
mean={k:list(map(statistics.mean,zip(*(s[k] for s in raw)))) for k in raw[0]}
for b in [6000,15000]:
    for m in ['base','reuse','probe','dynamic','stall','fallback','online']:
        rows=[mean[f'{b}_{m}_{g}'] for g in ['related','uniform','unrelated']]
        print(b,m,*[round(v[0]*100,2) for v in rows],round(sum(v[3] for v in rows)*1200),round(sum(v[4] for v in rows)*1200))
with open('native_cognition_194_results.json','w') as f:json.dump(dict(columns=['exact','expansions','switches','rescued_vs_budget_policy','lost_vs_budget_policy'],mean=mean,raw=raw),f,indent=2)
