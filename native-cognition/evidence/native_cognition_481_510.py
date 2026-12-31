import numpy as np
from itertools import combinations_with_replacement
rng=np.random.default_rng(481)
def phi(x):
 return np.column_stack([np.ones(len(x)),x]+[x[:,i]*x[:,j] for i,j in combinations_with_replacement(range(8),2)])
def fit(X,y,idx):
 w=np.zeros(45); w[idx]=np.linalg.lstsq(X[:,idx],y,rcond=None)[0]; return w
old=np.array([1,4,10,19,30]); allidx=np.arange(45)
for n in [16,32,64,128]:
 for mode in ['shared','novel','mixed']:
  rows=[]
  for _ in range(100):
   idx=old if mode=='shared' else rng.choice(np.setdiff1d(allidx,old),5,False) if mode=='novel' else np.r_[rng.choice(old,3,False),rng.choice(np.setdiff1d(allidx,old),2,False)]
   w=np.zeros(45); w[idx]=rng.normal(size=5)
   X=phi(rng.normal(size=(n,8))); y=X@w+rng.normal(0,.05,n)
   T=phi(rng.normal(size=(256,8))); target=T@w
   a,b=fit(X,y,old),fit(X,y,allidx)
   # Select using independent validation, equal extra observations for all methods.
   V=phi(rng.normal(size=(16,8))); v=V@w+rng.normal(0,.05,16)
   choose=np.mean((V@a-v)**2)<=np.mean((V@b-v)**2)
   rows.append([np.mean((T@a-target)**2),np.mean((T@b-target)**2),np.mean((T@(a if choose else b)-target)**2),choose])
  print(n,mode,*np.round(np.mean(rows,axis=0),5))
