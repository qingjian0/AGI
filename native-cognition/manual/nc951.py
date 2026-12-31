import numpy as np
from itertools import combinations
rng=np.random.default_rng(951)
def basis(x): return np.column_stack([np.ones_like(x),x,x*x,np.sin(3*x),np.cos(3*x)])
subs=[s for k in range(1,6) for s in combinations(range(5),k)]
for noise in [.05,.2,.5]:
 for n in [16,64]:
  out=[]
  for i in range(200):
   x=rng.uniform(-1,1,n); z=rng.uniform(-2,2,256); A=basis(x); B=basis(z); w=np.zeros(5); ids=rng.choice(np.arange(1,5),2,False); w[ids]=rng.choice([-1,1],2)*rng.uniform(.5,1.5,2); y=A@w+rng.normal(0,noise,n); truth=B@w
   fits=[]
   for s in subs:
    v=np.linalg.lstsq(A[:,s],y,rcond=None)[0]; rss=np.sum((y-A[:,s]@v)**2); score=n*np.log(max(rss/n,1e-12))+len(s)*np.log(n); fits.append((score,np.mean((B[:,s]@v-truth)**2),set(s)==set(ids),len(s)))
   single=min((f for f in fits if f[3]==1)); sparse=min(fits); full=fits[-1]; out.append([single[1],sparse[1],full[1],sparse[2]])
  print(noise,n,*np.mean(out,axis=0).round(5))
