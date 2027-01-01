import numpy as np,json,time
start=time.time(); rng=np.random.default_rng(126)
X=((np.arange(16)[:,None]>>np.arange(4))&1).astype(np.uint8)
# 64 hypotheses: affine + optional x0*x3 interaction
H=[]
for mask in range(64):
 c=np.array([(mask>>j)&1 for j in range(4)],dtype=np.uint8)
 y=(X@c)%2
 y^=(mask>>4)&1
 y^=(((mask>>5)&1)*(X[:,0]&X[:,3])).astype(np.uint8)
 H.append(y)
H=np.asarray(H,dtype=np.uint8)
# base experiments only have x3=0, new experiments are x3=1 via compositional bit flip
base=np.arange(8); extended=np.arange(8,16)
results=[]
for noise in [0.0,0.05]:
 for strategy in ['base_only','random_construct','disagreement_construct']:
  exact=[]; pred=[]; novel=[]
  for seed in range(5):
   r=np.random.default_rng(12600+seed)
   for task in range(200):
    target=int(r.integers(64)); observed=[]; labels=[]
    # initial four base-domain experiments, sample without replacement
    initial=r.choice(base,size=4,replace=False).tolist()
    for x in initial:
     observed.append(x); labels.append(int(H[target,x])^int(r.random()<noise))
    constructed=0
    for step in range(4):
     candidates=base if strategy=='base_only' else extended
     remaining=[int(v) for v in candidates if int(v) not in observed]
     if not remaining:break
     errors=(H[:,observed]!=np.asarray(labels,dtype=np.uint8)).sum(axis=1)
     # probabilistic posterior handles noise and avoids zero-mass cases
     logw=-errors*(3.0 if noise else 6.0)
     w=np.exp(logw-logw.max()); w/=w.sum()
     if strategy=='disagreement_construct':
      p=w@H[:,remaining]
      x=remaining[int(np.argmax(p*(1-p)))]
     else:x=int(r.choice(remaining))
     constructed+=int(x>=8)
     observed.append(x);labels.append(int(H[target,x])^int(r.random()<noise))
    errors=(H[:,observed]!=np.asarray(labels,dtype=np.uint8)).sum(axis=1)
    logw=-errors*(3.0 if noise else 6.0)
    w=np.exp(logw-logw.max());w/=w.sum()
    # deterministic posterior tie-breaking using seeded random to avoid favoring low-index hypotheses
    chosen=int(r.choice(np.flatnonzero(np.isclose(w,w.max()))))
    exact.append(int(np.array_equal(H[chosen],H[target])))
    unseen=[i for i in range(16) if i not in observed]
    pred.append(float(np.mean(H[chosen,unseen]==H[target,unseen])))
    novel.append(constructed)
  results.append(dict(noise=noise,strategy=strategy,tasks=len(exact),exact_accuracy=round(float(np.mean(exact)),4),unseen_accuracy=round(float(np.mean(pred)),4),constructed_mean=round(float(np.mean(novel)),2)))
out=dict(description='Finite Boolean hypothesis identification; generated actions flip fourth bit into initially unavailable domain',hypotheses=64,base_actions=8,constructed_actions=8,initial_observations=4,additional_actions=4,seeds=5,tasks_per_seed=200,results=results,seconds=round(time.time()-start,3),limitations=['All 64 target functions are pre-enumerated','Constructed action grammar is manually defined','No neural network training','No causal discovery or open-world scientific experiments'])
with open('/mnt/data/native_cognition_126_results.json','w') as f:json.dump(out,f,ensure_ascii=False,indent=2)
print(json.dumps(out,ensure_ascii=False,indent=2))
