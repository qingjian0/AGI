import numpy as np,csv
from pathlib import Path
p=Path(__file__).parent
X=((np.arange(64)[:,None]>>np.arange(6))&1).astype(np.uint8)
# Online Bayesian knowledge state, with latent noise and optional context reset.
H=np.unique(np.array([X[:,i] for i in range(6)]+[X[:,i]^X[:,j] for i in range(6) for j in range(i+1,6)]+[X[:,i]&X[:,j] for i in range(6) for j in range(i+1,6)]),axis=0)
eps=np.array([.01,.1,.2,.35]); N=len(H)
def norm(w): return w/w.sum()
rows=[]
for seed in range(5):
 rng=np.random.default_rng(seed+338)
 for noise in (0,.1,.2,.3):
  for mode in ('random','active'):
   for trial in range(100):
    a,b=rng.choice(N,2,replace=False); w=np.ones((N,4))/(N*4); fixed=np.ones_like(w)/w.size; memory={}; acc=[]; base=[]; errs=[]
    for phase,target in enumerate((a,b,a)):
     context=phase%2
     if context in memory: w=memory[context].copy()
     else: w=np.ones_like(w)/w.size
     used=[]
     for t in range(12):
      pred=w.sum(1)@H; avail=np.setdiff1d(np.arange(64),used)
      if mode=='active':
       py=(w*(1-eps)) .sum(1)@H+(w*eps).sum(1)@(1-H)
       x=avail[np.argmin(abs(py[avail]-.5))]
      else: x=rng.choice(avail)
      used.append(x); y=int(H[target,x])^int(rng.random()<noise)
      like=np.where(H[:,x,None]==y,1-eps,eps); w=norm(w*like); fixed=norm(fixed*like)
      test=np.setdiff1d(np.arange(64),used)
      acc.append(np.mean((w.sum(1)@H[:,test]>=.5)==H[target,test])); base.append(np.mean((fixed.sum(1)@H[:,test]>=.5)==H[target,test])); errs.append(abs(w.sum(0)@eps-noise))
     memory[context]=w.copy()
    for phase in range(3):
     for step in (1,4,12):
      k=phase*12+step-1; rows.append([seed,noise,mode,trial,phase,step,acc[k],base[k],errs[k]])
with open(p/'native_cognition_338_360_results.csv','w') as f:
 w=csv.writer(f);w.writerow(['seed','noise','query','trial','phase','step','context_memory','no_reset','noise_abs_error']);w.writerows(rows)
for noise in (0,.1,.2,.3):
 for mode in ('random','active'):
  for phase in (0,1,2):
   r=np.array([x[6:] for x in rows if x[1]==noise and x[2]==mode and x[4]==phase and x[5]==4]); print(noise,mode,phase,np.round(r.mean(0),4))
