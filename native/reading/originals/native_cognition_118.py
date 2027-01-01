import numpy as np,json,time,itertools
from pathlib import Path
start=time.time(); X=((np.arange(64)[:,None]>>np.arange(6))&1).astype(bool).T
# Three-variable macro learned in prior tasks is assumed available.
fixed=(X[0]&X[1])^X[2]
base=list(X)
for i,j in itertools.combinations(range(6),2):
 for op in (np.logical_and,np.logical_or,np.logical_xor): base.append(op(X[i],X[j]))
macros=np.array([(X[i]&X[j])^X[k] for i,j in itertools.combinations(range(6),2) for k in range(6) if k not in (i,j)])
def pool(m):
 return np.array([op(a,b) for a in m for b in X for op in (np.logical_and,np.logical_or,np.logical_xor)])
B=pool(base); F=pool([fixed]); A=pool(macros)
# Match candidate scoring budget: 918 per task, including routing scores.
rows=[]
for seed in range(5):
 rng=np.random.default_rng(seed)
 for family in ('related','unrelated','simple'):
  for n in (16,32):
   for noise in (0,.05):
    scores=np.zeros(3); trials=100
    for _ in range(trials):
     a,b,c,d,e,f=rng.permutation(6)
     y=((X[a]&X[b])^X[c])&X[d] if family=='related' else ((X[a]|X[b])&(X[c]^X[d]))^X[e] if family=='unrelated' else X[a]^X[b]
     ix=rng.choice(64,n,replace=False); obs=y[ix]^(rng.random(n)<noise)
     # Route using best observed extension of each macro. Score 60*18 candidates in full would exceed budget;
     # use 20 randomly selected bindings, then rank all their extensions.
     selected=rng.choice(len(macros),20,replace=False)
     # 918 evaluations each, random sampling with replacement where needed.
     pools=[B, np.concatenate([B,F]),np.concatenate([B,pool(macros[selected])])]
     for j,P in enumerate(pools):
      ids=rng.choice(len(P),918,replace=len(P)<918); Q=P[ids]; err=(Q[:,ix]!=obs).sum(1); pred=Q[err.argmin()]; scores[j]+=np.array_equal(pred,y)
    rows.append(dict(seed=seed,family=family,n=n,noise=noise,accuracy=(scores/trials).tolist()))
result={'rows':rows,'seconds':time.time()-start,'trials_per_row':100,'budget':918}
Path(__file__).with_name('native_cognition_118_results.json').write_text(json.dumps(result,indent=2))
for family in ('related','unrelated','simple'):
 for n in (16,32):
  for noise in (0,.05):
   print(family,n,noise,np.mean([r['accuracy'] for r in rows if (r['family'],r['n'],r['noise'])==(family,n,noise)],axis=0)*100)
print(result['seconds'])
