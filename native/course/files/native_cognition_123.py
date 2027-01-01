import numpy as np,json
from pathlib import Path
# 4-bit inputs, 32 affine boolean functions
X=((np.arange(16)[:,None]>>np.arange(4))&1).astype(np.uint8)
H=[]
for m in range(16):
 for b in range(2): H.append(((X*((m>>np.arange(4))&1)).sum(1)%2)^b)
H=np.array(H,dtype=np.uint8)
N=300; T=80; switch=40
out={}
for noise in (0.,.1):
 stats={k:[] for k in ('frozen','cumulative','window12','reset_on_surprise')}
 for seed in range(5):
  rng=np.random.default_rng(2026+seed)
  for task in range(N):
   a,b=rng.choice(32,2,replace=False)
   xs=rng.integers(0,16,T)
   ys=H[np.where(np.arange(T)<switch,a,b),xs].copy()
   ys^=(rng.random(T)<noise).astype(np.uint8)
   # evaluate predictions before seeing current label; each method own state
   errs={k:[] for k in stats}
   histx=[]; histy=[]; reset_start=0; prev_mismatch=[]
   for t,(x,y) in enumerate(zip(xs,ys)):
    def choose(start=0):
     if t==start:return a if t==0 else 0
     xx=np.array(histx[start:]); yy=np.array(histy[start:]); scores=(H[:,xx]!=yy).sum(axis=1)
     return int(np.argmin(scores))
    if t<switch: frozen_idx=choose(0)
    models={'frozen':frozen_idx if t>=switch else choose(0),'cumulative':choose(0),'window12':choose(max(0,t-12)),'reset_on_surprise':choose(reset_start)}
    for k,h in models.items():errs[k].append(int(H[h,x]!=H[b if t>=switch else a,x]))
    # detect drift from current reset model, on last 8 observed mismatches; conservative threshold
    mismatch=int(H[models['reset_on_surprise'],x]!=y)
    prev_mismatch.append(mismatch)
    if len(prev_mismatch)>=8 and sum(prev_mismatch[-8:])>=6:
     reset_start=t+1;prev_mismatch=[]
    histx.append(x);histy.append(y)
   for k in stats:stats[k].append([np.mean(errs[k][40:52]),np.mean(errs[k][52:80]),np.mean(errs[k][40:80])])
 out[str(noise)]={k:{'early':round(float(np.mean(np.array(v)[:,0])),4),'late':round(float(np.mean(np.array(v)[:,1])),4),'post':round(float(np.mean(np.array(v)[:,2])),4)} for k,v in stats.items()}
Path('/mnt/data/native_cognition_123_results.json').write_text(json.dumps({'tasks_per_noise':1500,'seeds':5,'steps_per_task':80,'switch_step':40,'metric':'true rule disagreement probability at sampled inputs, excluding observation noise','results':out},indent=2))
print(json.dumps(out,indent=2))
