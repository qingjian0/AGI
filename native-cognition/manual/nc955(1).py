import numpy as np
from sklearn.cluster import KMeans
import csv
rng=np.random.default_rng(955)
d=24;r=3
rows=[]
for seed in range(5):
 B=np.linalg.qr(rng.normal(size=(d,9)))[0].T.reshape(3,r,d)
 W=[]
 for j in range(2):
  for _ in range(100):
   w=B[j].T@rng.normal(size=r); X=rng.normal(size=(64,d)); y=X@w+.2*rng.normal(size=64); W.append(np.linalg.lstsq(X,y,rcond=None)[0])
 W=np.array(W); single=np.linalg.svd(W,full_matrices=False)[2][:3].T
 # cluster by projection residual, invariant to sign
 F=np.array([np.outer(w,w).ravel()/(w@w+1e-9) for w in W]); lab=KMeans(n_clusters=2,n_init=5,random_state=seed).fit_predict(F)
 bases=[np.linalg.svd(W[lab==j],full_matrices=False)[2][:3].T for j in range(2)]
 for n in (8,24,64):
  for typ in ('known','mixed','unknown'):
   for _ in range(100):
    w=B[rng.integers(2)].T@rng.normal(size=r) if typ=='known' else B[2].T@rng.normal(size=r) if typ=='unknown' else (B[0].T@rng.normal(size=r)+B[1].T@rng.normal(size=r))/np.sqrt(2)
    X=rng.normal(size=(n,d)); y=X@w+.2*rng.normal(size=n)
    Ps=[np.eye(d),single@single.T,*[b@b.T for b in bases]]
    regs=[np.eye(d)*.1]+[.1*p+10*(np.eye(d)-p) for p in Ps[1:]]
    def fit(x,y,R):return np.linalg.solve(x.T@x+R,x.T@y)
    ws=[fit(X,y,R) for R in regs]; scores=[]
    for R in regs:
     err=0
     for test in np.array_split(np.arange(n),4):
      train=np.setdiff1d(np.arange(n),test); err+=np.sum((X[test]@fit(X[train],y[train],R)-y[test])**2)
     scores.append(err)
    ids=[0,1,2+np.argmin(scores[2:]),np.argmin([scores[i] for i in [0,1,2,3]])]
    rows.append([seed,n,typ,*[np.sum((ws[i]-w)**2) for i in ids]])
with open('/mnt/data/nc955_results.csv','w') as f:
 writer=csv.writer(f);writer.writerow(['seed','n','type','independent','single','multi_forced','multi_reject']);writer.writerows(rows)
for n in (8,24,64):
 for t in ('known','mixed','unknown'):
  a=np.array([x[3:] for x in rows if x[1]==n and x[2]==t]);print(n,t,np.round(a.mean(0),4))
