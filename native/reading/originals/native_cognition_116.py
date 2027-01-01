import numpy as np,json,time
from pathlib import Path
start=time.perf_counter(); n=6; mask=(1<<(1<<n))-1
x=[sum(((j>>i)&1)<<j for j in range(1<<n)) for i in range(n)]
def search(obs,y,budget,recursive):
 pool=list(dict.fromkeys([0,mask]+x)); seen=set(pool); cost=0
 def score(v):return ((v^y)&obs).bit_count()
 best=min(pool,key=score)
 for depth in range(3 if recursive else 1):
  front=sorted(pool,key=score)[:24]; new=[]
  for a in front:
   for b in pool[:64]:
    for v in (a&b,a^b,a|b):
     if cost>=budget:return best,cost
     cost+=1
     if v not in seen:
      seen.add(v);new.append(v)
      if score(v)<score(best):best=v
  pool=sorted(pool+new,key=score)[:64]
 return best,cost
rows=[]
for seed in range(5):
 rng=np.random.default_rng(seed)
 for family in range(3):
  for count in (16,32,64):
   for noise in (0,.05):
    hits=[0,0]; acc=[0,0]; costs=[0,0]
    for _ in range(40):
     a,b,c,d,e,f=[x[i] for i in rng.permutation(n)]
     target=[a^b,(a&b)^c,((a&b)^c)&(d|e)][family]
     ids=rng.choice(64,count,replace=False); obs=sum(1<<int(i) for i in ids); y=target
     for i in ids:
      if rng.random()<noise:y^=1<<int(i)
     for m in range(2):
      pred,cost=search(obs,y,6000,bool(m));hits[m]+=pred==target;acc[m]+=1-(pred^target).bit_count()/64;costs[m]+=cost
    rows.append(dict(seed=seed,family=family,count=count,noise=noise,exact=[v/40 for v in hits],bit=[v/40 for v in acc],cost=[v/40 for v in costs]))
result=dict(rows=rows,seconds=time.perf_counter()-start)
Path(__file__).with_name('native_cognition_116_results.json').write_text(json.dumps(result,indent=2))
for f in range(3):
 for c in (16,32,64):
  for noise in (0,.05):
   r=[r for r in rows if (r['family'],r['count'],r['noise'])==(f,c,noise)];print(f,c,noise,*[np.mean([v[k] for v in r],axis=0).round(4) for k in ('exact','bit','cost')])
print(result['seconds'])
