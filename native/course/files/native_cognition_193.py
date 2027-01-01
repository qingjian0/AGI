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
    idx=list(map(dict,libs))
    excluded={y for cases in tests.values() for y,_ in cases}
    cal=r.sample([y for y,p in pool if len(p)==8 and y not in excluded],512)
    examples=[table(p) for p in train]
    # Calibration features: distance to nearest solved training program on 12 probes.
    def distance(x,z):
        a=int.from_bytes(z,'big')
        return min((a^int.from_bytes(x.translate(t),'big')).bit_count() for t in examples)
    probes=[bytes(r.sample(range(256),12)) for _ in cal]
    ds=[distance(x,x.translate(y)) for y,x in zip(cal,probes)]
    threshold=statistics.median(ds)
    policies={}
    for b in (6000,15000):
        def reward(y,i):
            c=idx[i].get(y,b+1)
            return (c<=b)-.05*min(c,b)/b
        gains=[reward(y,1)-reward(y,0) for y in cal]
        policies[b]=[statistics.mean(gains[j] for j in sorted(range(len(cal)),key=lambda j:abs(ds[j]-d))[:80])>0 for d in range(97)]
    for group,cases in tests.items():
        for target,x in cases:
            z=x.translate(target)
            d=distance(x,z)
            def search(lib):
                for y,c in lib:
                    if x.translate(y)==z:return c,y
                return 15001,None
            hits=list(map(search,libs))
            for b in (6000,15000):
                for mode,i in [('base',0),('reuse',1),('similar',int(d<=threshold)),('value',int(policies[b][d])),('parallel',2)]:
                    if i==2:
                        cost,y=min([(max(0,2*c-1+j),a) for j,(c,a) in enumerate(hits)],key=lambda v:v[0])
                    else:cost,y=hits[i]
                    solved=cost<=b
                    key=f'{b}_{mode}_{group}'
                    out.setdefault(key,[]).append([int(solved and y==target),min(cost,b),int(solved and y!=target),i])
    return dict(macro=macro,threshold=threshold,policies=policies,results={k:list(map(statistics.mean,zip(*v))) for k,v in out.items()})
raw=[run(i) for i in range(10)]
mean={k:list(map(statistics.mean,zip(*(s['results'][k] for s in raw)))) for k in raw[0]['results']}
for k,v in mean.items():print(k,round(v[0]*100,2),round(v[1]),v[2],round(v[3],2))
with open('native_cognition_193_results.json','w') as f:json.dump(dict(columns=['exact','expansions','false_match','reuse_fraction_2_means_parallel'],mean=mean,raw=raw),f,indent=2)
