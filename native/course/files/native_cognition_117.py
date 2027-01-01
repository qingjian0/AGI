import numpy as np,json,time,itertools
from pathlib import Path
start=time.perf_counter(); n=6; mask=(1<<64)-1
x=[sum(((j>>i)&1)<<j for j in range(64)) for i in range(n)]
# learn reusable truth-table structures from source tasks; no target labels used for memory
atoms=[0,mask]+x
def search(obs,y,budget,extra=(),penalty=0):
 pool={v:0 for v in atoms}; pool.update({v:1 for v in extra if v not in pool}); seen=dict(pool); cost=0
 def score(v):return ((v^y)&obs).bit_count()+penalty*seen[v]
 best=min(pool,key=score)
 for depth in range(4):
  front=sorted(pool,key=score)[:16]; new={}
  for a in front:
   for b in list(pool)[:48]:
    for v in (a&b,a^b,a|b):
     if cost>=budget:return best,cost
     cost+=1; c=seen[a]+seen[b]+1
     if v not in seen:
      seen[v]=c;new[v]=c
      if score(v)<score(best):best=v
  pool=dict((v,seen[v]) for v in sorted(list(pool)+list(new),key=score)[:48])
 return best,cost
rows=[]
for seed in range(5):
 rng=np.random.default_rng(seed); memory=[]; source_cost=0
 for a,b,c in [(0,1,2),(1,2,3),(2,3,4),(3,4,5)]:
  target=(x[a]&x[b])^x[c]; pred,cost=search(mask,target,6000); source_cost+=cost
  # retain only independently validated source solutions
  if pred==target:memory.append(pred)
 for family in ('related','unrelated','simple'):
  for count in (16,32):
   for noise in (0,.05):
    hits=np.zeros(3); costs=np.zeros(3)
    for _ in range(40):
     a,b,c,d,e,f=rng.permutation(6); i=int(rng.integers(4)); core=(x[i]&x[i+1])^x[i+2]
     target=core&(x[d]|x[e]) if family=='related' else ((x[a]|x[b])^x[c])&(x[d]^x[e]) if family=='unrelated' else x[a]^x[b]
     ids=rng.choice(64,count,replace=False); obs=sum(1<<int(j) for j in ids); y=target
     for j in ids:
      if rng.random()<noise:y^=1<<int(j)
     for m,(extra,p) in enumerate([((),0),(memory,0),(memory,.5)]):
      pred,cost=search(obs,y,2000,extra,p);hits[m]+=pred==target;costs[m]+=cost
    rows.append(dict(seed=seed,family=family,count=count,noise=noise,exact=(hits/40).tolist(),cost=(costs/40).tolist(),memory=len(memory),source_cost=source_cost))
result=dict(rows=rows,seconds=time.perf_counter()-start)
Path(__file__).with_name('native_cognition_117_results.json').write_text(json.dumps(result,indent=2))
for f in ('related','unrelated','simple'):
 for c in (16,32):
  for noise in (0,.05):
   r=[v for v in rows if (v['family'],v['count'],v['noise'])==(f,c,noise)];print(f,c,noise,np.mean([v['exact'] for v in r],axis=0),np.mean([v['cost'] for v in r],axis=0))
print('memory',rows[0]['memory'],'source cost',rows[0]['source_cost'],'seconds',result['seconds'])
