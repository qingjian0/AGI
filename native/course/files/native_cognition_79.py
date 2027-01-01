"""Python 3 标准库。六个布尔变量、完整真值表、精确程序搜索。"""
from itertools import permutations,product
from collections import Counter
import operator
ops={'&':operator.and_,'|':operator.or_,'^':operator.xor}
X=[sum(((i>>j)&1)<<i for i in range(64)) for j in range(6)]
def search(budget,macro=None,limit=False):
    found={v:(0,j) for j,v in enumerate(X)}
    levels=[list(found)]
    uses=set()
    count=0
    if macro:
        outer,inner=macro
        for i,j,k in permutations(range(6),3):
            v=ops[outer](X[i],ops[inner](X[j],X[k]))
            count+=1
            if v not in found:
                found[v]=(count,('macro',i,j,k))
                levels[0].append(v)
                uses.add(v)
    for size in range(1,10):
        layer=[]
        for a in range((size-1)//2+1):
            b=size-1-a
            for i,u in enumerate(levels[a]):
                for j,v in enumerate(levels[b]):
                    if a==b and j<=i:continue
                    if limit and u in uses and v in uses:continue
                    for name,f in ops.items():
                        z=f(u,v)
                        count+=1
                        if z not in found:
                            found[z]=(count,(name,found[u][1],found[v][1]))
                            layer.append(z)
                            if u in uses or v in uses:uses.add(z)
                        if count>=budget:return found
        levels.append(layer)
    raise RuntimeError
# 将真值表按三变量子集切成8行，允许其余变量任意取值。
# 若一个三输入运算可代替这三个变量，则同一输出组内各行必须相同。
from itertools import combinations
import random
keys=list(product(ops,repeat=2))
keys=[("&","^"),("|","&")]+[k for k in keys if k not in [("&","^"),("|","&")]]
groups={}
for abc in combinations(range(6),3):
    rem=sorted(set(range(6))-set(abc))
    cols=[sum(((i>>j)&1)<<bit for j,bit in enumerate(rem)) for i in range(8)]
    rows=[sum(((i>>j)&1)<<bit for j,bit in enumerate(abc)) for i in range(8)]
    lookup={}
    for k,(a,b) in enumerate(keys):
        for i,j,l in permutations(abc):
            v=ops[a](X[i],ops[b](X[j],X[l]))
            pat=tuple((v>>z)&1 for z in rows)
            lookup[pat]=(k,v)
    groups[abc]=(rows,cols,lookup)
def route(y):
    matches=[]
    for abc,(rows,cols,lookup) in groups.items():
        vals=[tuple((y>>(i+j))&1 for j in cols) for i in rows]
        if len(set(vals))!=2:continue
        pat=tuple(int(v!=vals[0]) for v in vals)
        if pat in lookup: matches.append((*lookup[pat],abc))
    return sorted(matches)
def tasks(out,inner):
    return {ops[last](X[e],ops[first](X[d],ops[out](X[c],ops[inner](X[a],X[b]))))
            for a,b,c,d,e in permutations(range(6),5) for first,last in product(ops,repeat=2)}
same=tasks('&','^')
other=tasks('|','&')-same
combined={op(X[a]&(X[b]^X[c]),X[d]|(X[e]&X[f])) for a,b,c,d,e,f in permutations(range(6)) for op in ops.values()}
assert not combined&(same|other)
tables=[search(50000,m,True) for m in keys]+[search(50000)]
def solved(y,i,n):return tables[i].get(y,(10**9,))[0]<=n
print('Full truth tables. Candidate counts exclude routing (20 partitions per task), indexed searches reused across targets.')
for label,S in [('related',same),('different',other),('combined',combined)]:
    routes={y:route(y) for y in S}
    print(label,len(S),'targets')
    for n in [12000,50000]:
        print('budget',n,'base/fixed',*[round(100*sum(solved(y,i,n) for y in S)/len(S),2) for i in [-1,0]])
        for L in [1,2,5,9]:
            count=[0]*5
            for y,r in routes.items():
                m=[v for v in r if v[0]<L]
                k=m[0][0] if m else -1
                s=0
                good=False
                for (_,u,a),(_,v,b) in combinations(m,2):
                    if set(a)&set(b):continue
                    for op in ops.values():
                        s+=1
                        if op(u,v)==y:good=True;break
                    if good:break
                count[0]+=any(solved(y,i,n//L) for i in range(L))
                count[1]+=solved(y,k,n)
                count[2]+=good or solved(y,k,n-s)
                count[3]+=bool(m)
                count[4]+=good
            print('library',L,'equal, route, route+pair, matched, pair hits %',*[round(100*v/len(S),2) for v in count])
    rng=random.Random(79)
    runs=[]
    for _ in range(50):
        order=rng.sample(range(9),9)
        runs.append(100*sum(solved(y,min((k for k,_,_ in m),key=order.index,default=-1),12000)
                            for y,m in routes.items())/len(S))
    print('single route 9 tools 12000 shuffled priority min mean max',min(runs),sum(runs)/len(runs),max(runs))
old={X[d]|(X[c]&(X[a]^X[b])) for a,b,c,d in permutations(range(6),4)}
print('matches on 180 old tasks',Counter(k for z in old for k in set(i for i,_,_ in route(z))))
print('library order',keys)
