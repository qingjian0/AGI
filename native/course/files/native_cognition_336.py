import numpy as np, csv, time
from itertools import combinations
rng=np.random.default_rng(336)
d=6; X=((np.arange(64)[:,None]>>np.arange(d))&1).astype(np.uint8)
# Generate semantic-distinct expressions by increasing tree size.
levels={1:{tuple(X[:,i]):f'x{i}' for i in range(d)}}; seen=dict(levels[1])
for size in (3,5,7):
 out={}
 for a in range(1,size-1,2):
  b=size-1-a
  for u,us in levels[a].items():
   for v,vs in levels[b].items():
    for op,fn in [('^',np.bitwise_xor),('&',np.bitwise_and)]:
     k=tuple(fn(u,v))
     if k not in seen and k not in out: out[k]=f'({us}{op}{vs})'
 levels[size]=out; seen.update(out)
print('library',[(k,len(v)) for k,v in levels.items()])
keys=list(seen); H=np.array(keys,dtype=np.uint8); sizes=np.array([s for s,l in levels.items() for _ in l]); targets=[np.array(k,dtype=np.uint8) for k in levels[7]]
# Compare generated expressions with fixed degree-2 polynomial least-error sparse search (up to two terms).
F=np.column_stack([np.ones(64,dtype=np.uint8),X]+[X[:,i]&X[:,j] for i,j in combinations(range(d),2)])
B=np.unique(np.array([np.zeros(64,dtype=np.uint8)]+[F[:,i] for i in range(F.shape[1])]+[F[:,i]^F[:,j] for i,j in combinations(range(F.shape[1]),2)]),axis=0)
rows=[]
for n in [8,16,24,32]:
 vals=[]
 for _ in range(200):
  y=targets[rng.integers(len(targets))]; tr=rng.choice(64,n,replace=False); te=np.setdiff1d(np.arange(64),tr)
  p=H[np.argmin(np.sum(H[:,tr]!=y[tr],axis=1))]; q=B[np.argmin(np.sum(B[:,tr]!=y[tr],axis=1))]
  vals.append([np.mean(p[te]==y[te]),np.mean(q[te]==y[te]),np.all(p==y),np.all(q==y)])
 a=np.array(vals); delta=a[:,0]-a[:,1]; row=[n,*a.mean(0),delta.mean(),1.96*delta.std(ddof=1)/np.sqrt(len(a))]; rows.append(row); print(row)
with open('/mnt/data/native_cognition_336_results.csv','w') as f:
 w=csv.writer(f);w.writerow(['samples','generated_accuracy','fixed_accuracy','generated_exact','fixed_exact','paired_gain','gain_ci_halfwidth']);w.writerows(rows)
