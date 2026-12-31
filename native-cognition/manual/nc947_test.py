import numpy as np
from math import comb
rng=np.random.default_rng(947)
# indistinguishable on observed support; distinguish via intervention
n=10000
x=rng.integers(0,2,(n,8)); y=x.copy()
# hypotheses x and y agree on observed diagonal, independent query or deliberate off-diagonal
for noise in [0,.1,.2,.3,.4]:
 for k in [1,3,5,7]:
  a=rng.integers(0,2,(n,k)); b=rng.integers(0,2,(n,k)); flip=rng.random((n,k))<noise
  out=a^flip
  random=(np.sum(out==a,axis=1)-np.sum(out==b,axis=1)); active=np.sum(~flip,axis=1)-np.sum(flip,axis=1)
  score=lambda z: np.mean((z>0)+.5*(z==0))
  print(noise,k,round(score(random),4),round(score(active),4))
