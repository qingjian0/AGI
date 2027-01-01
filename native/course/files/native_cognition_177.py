"""Python standard library. Count candidate checks, including retrieval."""
import random,json,statistics,time
from collections import Counter
V=[sum(((j>>i)&1)<<j for j in range(16)) for i in range(4)]
M=65535
ops={'and':lambda a,b:a&b,'or':lambda a,b:a|b,'xor':lambda a,b:a^b,
     'nand':lambda a,b:M^(a&b),'eq':lambda a,b:M^(a^b),'nor':lambda a,b:M^(a|b)}
extra=list(ops)[2:]
def build(keys):
    layers=[dict.fromkeys(V,'base')];seen=set(V);attempts=0
    for n in range(1,4):
        d={}
        def add(z,k):
            nonlocal attempts
            attempts+=1
            if z not in seen:d.setdefault(z,k)
        for a,k in layers[-1].items():add(M^a,k)
        for i in range((n-1)//2+1):
            for a,u in layers[i].items():
                for b,v in layers[n-1-i].items():
                    for k in ['and','or']+keys:
                        add(ops[k](a,b),k if k in extra else u if u!='base' else v)
        seen.update(d);layers.append(d)
    return [(z,k) for d in layers for z,k in d.items()],attempts
lib={k:build(extra if k=='all' else [] if k=='base' else [k]) for k in ['base','all']+extra}
def tasks(seed):
    r=random.Random(seed)
    stream=[]
    for block in ['xor','and','eq','xor']:
        for _ in range(60):
            a,b,c,d=r.sample(V,4)
            y=ops[block](a,b)&c if block!='and' else (a&b)|c
            mask=sum(1<<i for i in r.sample(range(16),12))
            stream.append((mask,y&mask,y))
    return stream
def run(stream,mode):
    freq=Counter();cache={};rows=[];used=set()
    start=time.perf_counter()
    for m,label,y in stream:
        cost=0;hit=False;z=None
        if mode in ('sleep','recursive','cache_all'):
            for v in list(cache)[::-1]:
                cost+=1
                if v&m==label:z=v;hit=True;break
            if mode=='recursive' and not hit:
                for v in list(cache)[::-1]:
                    for a in V:
                        cost+=1
                        if (v^a)&m==label:z=v^a;break
                    if z!=None:break
        if z==None:
            if mode=='cache_all':key='all'
            elif mode in ('base','all'):key=mode
            elif mode=='freq':key=max(extra,key=lambda k:freq[k])
            else:
                # Probe first 32 functions of each catalog. Favor shallow matches.
                best=100;key='base'
                for k in ['base']+extra:
                    used.add(k)
                    for i,(v,_) in enumerate(lib[k][0][:32]):
                        cost+=1
                        rank=((v&m)^label).bit_count()*40+i
                        if rank<best:best=rank;key=k
            if mode=='gain':
                # Run base and selected catalog in parallel, stop at first fit.
                keys=list(dict.fromkeys(['base',key]))
            else:keys=[key]
            if mode=='freq' and len(rows)%5==0:keys=['all']
            used.update(keys)
            for i in range(max(len(lib[k][0]) for k in keys)):
                for k in keys:
                    if i>=len(lib[k][0]):continue
                    v,tag=lib[k][0][i];cost+=1
                    if v&m==label:z=v;freq[tag]+=1;break
                if z!=None:break
        if z!=None and mode in ('sleep','recursive','cache_all'):
            cache.pop(z,None);cache[z]=1
            if len(cache)>32:cache.pop(next(iter(cache)))
        rows.append([z==y,cost,hit,z!=None])
    elapsed=time.perf_counter()-start
    return dict(mean=list(map(statistics.mean,zip(*rows))),blocks=[list(map(statistics.mean,zip(*rows[i:i+60]))) for i in range(0,240,60)],
                setup=sum(lib[k][1] for k in used),seconds=elapsed)
if __name__=='__main__':
    out={}
    for mode in ['base','all','freq','relevance','gain','sleep','recursive','cache_all']:
        rows=[run(tasks(s),mode) for s in range(5)]
        avg=list(map(statistics.mean,zip(*(r['mean'] for r in rows))))
        print(mode,avg,statistics.mean(r['setup'] for r in rows),[round(statistics.mean(r['blocks'][i][0] for r in rows),3) for i in range(4)])
        out[mode]=dict(mean=avg,raw=rows)
        shuffled=[]
        for s in range(5):
            stream=tasks(s);random.Random(s+500).shuffle(stream);shuffled.append(run(stream,mode))
        out[mode]['shuffled']=shuffled
        print('shuffled',list(map(statistics.mean,zip(*(r['mean'] for r in shuffled)))))
    with open('native_cognition_177_results.json','w') as f:json.dump(dict(columns=['exact','checks','cache_hit','fit'],blocks=['xor','and','eq','xor'],seeds=list(range(5)),methods=out),f,indent=2)
