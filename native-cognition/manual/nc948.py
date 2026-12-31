import numpy as np
# Candidate hypotheses agree with truth on x=0,1, but miss an anomaly at x=2.
# H0=[0,0,0], H1=[0,1,0]; truth in-library H1 or outside [0,1,1].
rng=np.random.default_rng(948)
N=20000
for noise in [0,.1,.2]:
 for k in [4,8,16]:
  for policy in ['discriminate','random','mixed']:
   x=np.ones((N,k),dtype=int) if policy=='discriminate' else rng.integers(0,3,(N,k)) if policy=='random' else np.tile(np.resize([1,2],k),(N,1))
   flip=rng.random((N,k))<noise
   y=((x!=0)^flip).astype(int)
   # anomaly detection via exact binomial tail under known noise; alpha .05
   from scipy.stats import binom
   m=(x==2).sum(1); s=((x==2)&(y==1)).sum(1)
   detect=binom.sf(s-1,m,noise)<.05
   y0=((x==1)^flip).astype(int)
   s0=((x==2)&(y0==1)).sum(1)
   false=binom.sf(s0-1,m,noise)<.05
   # known candidate identification, random tie
   vote=((2*y0-1)*(x==1)).sum(1)
   acc=(vote>0).mean()+.5*(vote==0).mean()
   print(noise,k,policy,round(acc*100,2),round(detect.mean()*100,2),round(false.mean()*100,2))
