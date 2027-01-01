import numpy as np,json,time
start=time.time(); X=((np.arange(16)[:,None]>>np.arange(4))&1).astype(int)
A=np.column_stack([np.ones(16,int),X]); B=np.column_stack([A]+[X[:,i]*X[:,j] for i in range(4) for j in range(i+1,4)])
C=((np.arange(2048)[:,None]>>np.arange(11))&1); H=(C@B.T)%2; complexity=C.sum(1); rows=[]
for seed in range(5):
 r=np.random.default_rng(seed)
 for family in ['linear','quadratic','cubic']:
  for noise in [0,.05]:
   for n in [8,16,32]:
    ids=r.integers(0,32 if family=='linear' else 2048,256); truth=H[ids].copy()
    if family=='cubic': truth^=X[:,0]*X[:,1]*X[:,2]
    obs=r.integers(0,16,(256,n)); y=np.take_along_axis(truth,obs,1)^(r.random((256,n))<noise)
    err=(H[:,obs].transpose(1,0,2)!=y[:,None,:]).sum(2); score=err+.15*complexity
    fixed=score[:,:32].argmin(1); expanded=score.argmin(1); gate=err[np.arange(256),fixed]>max(0,int(n*noise)); adaptive=np.where(gate,expanded,fixed)
    rows.append(dict(seed=seed,family=family,noise=noise,n=n,**{k:float(np.mean(np.all(H[v]==truth,1))) for k,v in [('fixed',fixed),('expanded',expanded),('adaptive',adaptive)]},expand_rate=float(gate.mean())))
out={'seconds':time.time()-start,'rows':rows}; json.dump(out,open('/mnt/data/native_cognition_115_results.json','w'),indent=2)
for f in ['linear','quadratic','cubic']:
 for noise in [0,.05]:
  for n in [8,16,32]:
   a=[x for x in rows if (x['family'],x['noise'],x['n'])==(f,noise,n)]; print(f,noise,n,*[round(100*np.mean([x[k] for x in a]),2) for k in ['fixed','expanded','adaptive','expand_rate']])
print(out['seconds'])
