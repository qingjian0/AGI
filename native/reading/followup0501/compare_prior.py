"""Run here with OPENBLAS_NUM_THREADS=1 python compare_prior.py."""
from pathlib import Path
import numpy as np
import csv
src=Path('../../../native-cognition/evidence/native_cognition_571_600.py')
exec(src.read_text().split('ps=[')[0])
W=np.loadtxt('controller.csv',delimiter=',')
with open('paired.csv','w') as f:
 out=csv.writer(f,lineterminator='\n')
 out.writerow(['budget','mode','method','mse','delta_vs_neutral','low95','high95','prefer_old'])
 for n in (16,32):
  for m in range(3):
   rows=[]
   for seed in range(5):
    rng=np.random.default_rng(501000+n*100+m*10+seed)
    for _ in range(100):
     X,y,T,w=task(n,m)
     models=np.stack([fit(X,y,p) for p in (1,1.5,2)])
     a=np.argmin(features(X,y)@W)
     b=np.argmin(np.sum((X@models.T-y[:,None])**2,axis=0))
     k=n*3//4
     c=np.argmin([np.mean((X[k:]@fit(X[:k],y[:k],p)-y[k:])**2) for p in (1,1.5,2)])
     ids=np.array([0,1,2,a,b,c])
     loss=np.mean((T@(models-w).T)**2,axis=0)
     rows.append((loss[ids],ids>0))
   L,P=map(np.array,zip(*rows))
   for j,name in enumerate(['neutral','fixed','strong','learned','residual','split_refit']):
    d=L[:,j]-L[:,0]
    h=1.96*d.std(ddof=1)/np.sqrt(len(d))
    out.writerow([n,m,name,L[:,j].mean(),d.mean(),d.mean()-h,d.mean()+h,P[:,j].mean()])
