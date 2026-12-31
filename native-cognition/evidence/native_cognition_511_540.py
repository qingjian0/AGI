import numpy as np
from itertools import combinations_with_replacement
rng=np.random.default_rng(511)
def phi(x):
 return np.column_stack([np.ones(len(x)),x]+[x[:,i]*x[:,j] for i,j in combinations_with_replacement(range(8),2)])
old=np.array([1,4,10,19,30]); ids=np.arange(45); novel=np.setdiff1d(ids,old)
def fit(X,y,idx):
 w=np.zeros(45); w[idx]=np.linalg.lstsq(X[:,idx],y,rcond=None)[0]; return w
def pursuit(X,y,prior):
 # Greedy residual search with prior preference; no validation or true support size required.
 scale=np.maximum(np.linalg.norm(X,axis=0),1e-12); selected=[]; w=np.zeros(45)
 for _ in range(min(10,len(y)//2)):
  r=y-X@w
  if np.linalg.norm(r)<=.07*np.sqrt(len(y)): break
  score=np.abs(X.T@r)/scale*prior; score[selected]=-1
  selected.append(int(np.argmax(score))); w=fit(X,y,selected)
 return w
for n in [16,32,64,128]:
 for mode in ['shared','novel','mixed']:
  rows=[]
  for _ in range(100):
   idx=old if mode=='shared' else rng.choice(novel,5,False) if mode=='novel' else np.r_[rng.choice(old,3,False),rng.choice(novel,2,False)]
   w=np.zeros(45); w[idx]=rng.normal(size=5)
   X=phi(rng.normal(size=(n,8))); y=X@w+rng.normal(0,.05,n); T=phi(rng.normal(size=(256,8)))
   prior=np.ones(45); prior[old]=1.5
   preds=[fit(X,y,old),fit(X,y,ids),pursuit(X,y,np.ones(45)),pursuit(X,y,prior)]
   rows.append([np.mean((T@(p-w))**2) for p in preds])
  print(n,mode,*[f'{v:.6f}' for v in np.mean(rows,axis=0)])
