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
def extract(tree):
    if isinstance(tree,int):return
    op,l,r=tree
    for leaf,sub in [(l,r),(r,l)]:
        if isinstance(leaf,int) and isinstance(sub,tuple) and all(isinstance(x,int) for x in sub[1:]) and len({leaf,*sub[1:]})==3:
            yield op,sub[0]
    yield from extract(l)
    yield from extract(r)
train={X[d]|(X[c]&(X[a]^X[b])) for a,b,c,d in permutations(range(6),4)}
base=search(50000)
counts=Counter(key for z in train for key in extract(base[z][1]))
key,hits=counts.most_common(1)[0]
# 源任务提供输入输出，先从最短解中挖掘子树。定义成本按两个基础操作计。
print('training',len(train),'motifs',counts,'net saved primitive symbols',hits-2)
print('last training solution at attempt',max(base[z][0] for z in train))
def tasks(out,inner):
    return {ops[last](X[e],ops[first](X[d],ops[out](X[c],ops[inner](X[a],X[b]))))
            for a,b,c,d,e in permutations(range(6),5) for first,last in product(ops,repeat=2)}-train
same=tasks('&','^')
other=tasks('|','&')-same
assert not (same & train or other & train)
print('new targets related / different',len(same),len(other))
print('budget, suite, baseline %, learned %, mean other macros %, half baseline + half learned %, at most one macro %')
def reached(table,n):return {v for v,(cost,_) in table.items() if cost<=n}
tables={m:search(50000,m) for m in product(ops,repeat=2)}
limited=search(50000,key,True)
for n in [3000,12000,50000]:
    for name,targets in [('related',same),('different',other)]:
        def rate(vals):return len(vals&targets)*100/len(targets)
        print(n,name,*[round(x,2) for x in (rate(reached(base,n)),rate(reached(tables[key],n)),
          sum(rate(reached(v,n)) for k,v in tables.items() if k!=key)/8,
          rate(reached(base,n//2)|reached(tables[key],n//2)),rate(reached(limited,n)))])
