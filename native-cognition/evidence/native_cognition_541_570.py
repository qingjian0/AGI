import numpy as np
from itertools import combinations_with_replacement
rng=np.random.default_rng(541)
old=np.array([1,4,10,19,30]); novel=np.setdiff1d(np.arange(45),old)
def phi(x):
 return np.column_stack([np.ones(len(x)),x]+[x[:,i]*x[:,j] for i,j in combinations_with_replacement(range(8),2)])
def pursuit(X,y,mode):
 scale=np.maximum(np.linalg.norm(X,axis=0),1e-12); sel=[]; w=np.zeros(45)
 for _ in range(min(10,len(y)//2)):
  r=y-X@w
  if np.linalg.norm(r)<=.07*np.sqrt(len(y)): break
  score=np.abs(X.T@r)/scale; score[sel]=0
  prior=np.ones(45)
  if mode=='fixed': prior[old]=1.5
  if mode=='adaptive':
   ratio=np.max(score[old])/(np.max(score[novel])+1e-12)
   prior[old]=1+0.5*np.clip((ratio-.5)/.5,0,1)
  if mode=='adaptive_decay':
   ratio=np.max(score[old])/(np.max(score[novel])+1e-12)
   prior[old]=1+0.5*np.clip((ratio-.5)/.5,0,1)*np.exp(-len(sel)/4)
  score*=prior; score[sel]=-1
  sel.append(int(np.argmax(score))); w[sel]=np.linalg.lstsq(X[:,sel],y,rcond=None)[0]
 return w
if __name__=='__main__':
 print('n mode neutral fixed adaptive adaptive_decay')
 for n in [16,32,64,128]:
  for mode in ['shared','novel','mixed']:
   rows=[]
   for _ in range(100):
    idx=old if mode=='shared' else rng.choice(novel,5,False) if mode=='novel' else np.r_[rng.choice(old,3,False),rng.choice(novel,2,False)]
    w=np.zeros(45); w[idx]=rng.normal(size=5)
    X=phi(rng.normal(size=(n,8))); y=X@w+rng.normal(0,.05,n); T=phi(rng.normal(size=(256,8)))
    rows.append([np.mean((T@(pursuit(X,y,m)-w))**2) for m in ['neutral','fixed','adaptive','adaptive_decay']])
   print(n,mode,*[f'{v:.6f}' for v in np.mean(rows,axis=0)])
