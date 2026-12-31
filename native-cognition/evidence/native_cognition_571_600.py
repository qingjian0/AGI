import numpy as np
from itertools import combinations_with_replacement
from pathlib import Path
rng=np.random.default_rng(571)
old=np.array([1,4,10,19,30]); novel=np.setdiff1d(np.arange(45),old)
def phi(x):
 return np.column_stack([np.ones(len(x)),x]+[x[:,i]*x[:,j] for i,j in combinations_with_replacement(range(8),2)])
def task(n,mode):
 idx=old if mode==0 else rng.choice(novel,5,False) if mode==1 else np.r_[rng.choice(old,3,False),rng.choice(novel,2,False)]
 w=np.zeros(45);w[idx]=rng.normal(size=5);X=phi(rng.normal(size=(n,8)));y=X@w+rng.normal(0,.05,n);T=phi(rng.normal(size=(128,8)));return X,y,T,w
def fit(X,y,p):
 scale=np.maximum(np.linalg.norm(X,axis=0),1e-12);sel=[];w=np.zeros(45)
 for _ in range(min(10,len(y)//2)):
  r=y-X@w
  if np.linalg.norm(r)<=.07*np.sqrt(len(y)):break
  s=np.abs(X.T@r)/scale;s[old]*=p;s[sel]=-1;sel.append(int(np.argmax(s)));w[sel]=np.linalg.lstsq(X[:,sel],y,rcond=None)[0]
 return w
def features(X,y):
 s=np.abs(X.T@y)/np.maximum(np.linalg.norm(X,axis=0),1e-12);s/=np.linalg.norm(y)+1e-12
 return np.array([1,np.log(len(y)/16),np.max(s[old]),np.max(s[novel]),np.mean(s[old]),np.mean(s[novel])])
ps=[1.,1.5,2.]; F=[]; L=[]
for n in [16,32,64]:
 for mode in range(3):
  for _ in range(100):
   X,y,T,w=task(n,mode);F.append(features(X,y));L.append([np.log1p(np.mean((T@(fit(X,y,p)-w))**2)) for p in ps])
F=np.array(F);L=np.array(L);W=np.linalg.solve(F.T@F+.01*np.eye(F.shape[1]),F.T@L)
np.save(Path(__file__).with_name('native_cognition_571_600_controller.npy'),W)
print('900 meta-training tasks; 900 independent test tasks; MSE')
print('n mode neutral fixed strong learned oracle')
for n in [16,32,64]:
 for mode in range(3):
  rows=[]; counts=np.zeros(3,int)
  for _ in range(100):
   X,y,T,w=task(n,mode);a=int(np.argmin(features(X,y)@W));counts[a]+=1;e=[np.mean((T@(fit(X,y,p)-w))**2) for p in ps];rows.append(e+[e[a],min(e)])
  print(n,mode,*[f'{v:.6f}' for v in np.mean(rows,0)],'choices',counts.tolist())
