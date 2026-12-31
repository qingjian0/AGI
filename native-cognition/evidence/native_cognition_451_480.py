import numpy as np
from itertools import combinations
rng=np.random.default_rng(451)
def features(x):
 return np.column_stack([np.ones(len(x)),x,x*x,*[x[:,i]*x[:,j] for i,j in combinations(range(8),2)]])
# Shared support is learned from previous tasks, not supplied to transfer estimator.
support=np.array([0,2,11,24,39]); X=features(rng.normal(size=(512,8)))
Y=X[:,support]@rng.normal(size=(5,16))
W=np.linalg.lstsq(X,Y,rcond=None)[0]; learned=np.argsort(np.linalg.norm(W,axis=1))[-5:]
print('learned support',sorted(learned),'true',sorted(support))
for shift in [False,True]:
 for n in [8,16,32,64]:
  scores=[]
  for _ in range(100):
   s=rng.choice(45,5,replace=False) if shift else support
   a=rng.normal(size=5); tr=features(rng.normal(size=(n,8))); te=features(rng.normal(size=(256,8)))
   y=tr[:,s]@a+rng.normal(scale=.05,size=n); target=te[:,s]@a
   preds=[te@np.linalg.lstsq(tr,y,rcond=None)[0],te[:,learned]@np.linalg.lstsq(tr[:,learned],y,rcond=None)[0]]
   scores.append([np.mean((p-target)**2) for p in preds])
  print(shift,n,np.round(np.mean(scores,axis=0),5))
