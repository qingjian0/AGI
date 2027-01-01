"""Standard library. Bit masks encode truth tables, not training labels."""
import itertools,random,json,statistics
from collections import Counter
M=65535
V=[sum(((j>>i)&1)<<j for j in range(16)) for i in range(4)]
def apply(code,a,b):
    return ((~a&~b if code&1 else 0)|(a&~b if code&2 else 0)|(~a&b if code&4 else 0)|(a&b if code&8 else 0))&M
def search(y,mask,macro=None):
    seen=set();levels=[];work=0
    for n in range(6):
        d={}
        def add(z,node):
            nonlocal work
            work+=1
            if z not in seen:d.setdefault(z,node)
        if n==0:
            for v in V:add(v,(v,))
        else:
            for a,s in levels[-1].items():add(M^a,(M^a,s))
            for i in range((n-1)//2+1):
                for a,s in levels[i].items():
                    for b,t in levels[n-1-i].items():
                        add(a&b,(a&b,s,t));add(a|b,(a|b,s,t))
                        if macro!=None:
                            z=apply(macro,a,b);add(z,(z,s,t))
        levels.append(d);seen.update(d)
        for z,node in d.items():
            if not (z^y)&mask:return node,work
    return None,work
def mine(node):
    if len(node)==1:return 0,set()
    parts=[mine(t) for t in node[1:]]
    size=1+sum(p[0] for p in parts)
    found=set().union(*(p[1] for p in parts))
    z=node[0]
    dep=[i for i in range(4) if any(((z>>j)^(z>>(j^(1<<i))))&1 for j in range(16))]
    if len(dep)==2 and size>=2:
        a,b=dep
        code=sum(((z>>j)&1)<<k for k,j in enumerate([0,1<<a,1<<b,(1<<a)+(1<<b)]))
        if apply(code,V[a],V[b])==apply(code,V[b],V[a]):found.add((code,size))
    return size,found
triples=list(itertools.permutations(V,3))
old=sorted({(a^b)|c for a,b,c in triples})
counts=Counter();setup=0
for y in old:
    node,w=search(y,M);setup+=w
    assert node and node[0]==y
    counts.update(mine(node)[1])
def saving(item):
    code,size=item
    return (size-1)*counts[item]-size
chosen=max(counts,key=saving)
macro=chosen[0]
tests=dict(transfer={(a^b)&c for a,b,c in triples},nested={a^b^c for a,b,c in triples},control={(a&b)|c for a,b,c in triples})
out={}
for name,ys in tests.items():
    assert not set(old)&ys
    for k in [12,16]:
        for op in [None,macro,7]:
            raw=[]
            for seed in range(5 if k==12 else 1):
                r=random.Random(seed)
                for y in sorted(ys):
                    for rep in range(5 if k==12 else 1):
                        mask=sum(1<<j for j in r.sample(range(16),k))
                        node,w=search(y,mask,op)
                        z=node[0] if node else 0
                        raw.append([int(node is not None),int(z==y),w,1-((z^y)&~mask).bit_count()/(16-k) if k<16 else None])
            key=f'{name}/{k}/{op}'
            avg=[statistics.mean(col) if col[0]!=None else None for col in zip(*raw)]
            print(key,avg);out[key]=dict(mean=avg,rows=raw)
print(counts,chosen,setup)
with open('native_cognition_176_results.json','w') as f:json.dump(dict(training=old,setup_attempts=setup,counts=str(counts),macro=macro,columns=['fit','exact','attempts','held_out'],tests=out),f,indent=2)
