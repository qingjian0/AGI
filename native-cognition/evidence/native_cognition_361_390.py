import numpy as np
from itertools import combinations
rng=np.random.default_rng(361)
for k in (2,3,4):
 for n in (32,128,512):
  scores=[]
  for seed in range(20):
   d=12; x=rng.choice([-1,1],(n,d)); t=rng.choice([-1,1],(2048,d)); idx=rng.choice(d,k,replace=False); y=x[:,idx].prod(1); z=t[:,idx].prod(1)
   w=np.linalg.lstsq(x,y,rcond=None)[0]; base=np.mean(np.where(t@w>=0,1,-1)==z)
   best=(-1,None,1)
   for j in range(1,5):
    ids=np.array(list(combinations(range(d),j))); f=x[:,ids].prod(2); c=(f*y[:,None]).mean(0); a=np.argmax(abs(c)); score=abs(c[a]);
    if score>best[0]: best=(score,ids[a],np.sign(c[a]))
   pred=t[:,best[1]].prod(1)*best[2]; scores.append((base,np.mean(pred==z),np.array_equal(np.sort(idx),best[1])))
  print(k,n,*np.round(np.mean(scores,0),4))
