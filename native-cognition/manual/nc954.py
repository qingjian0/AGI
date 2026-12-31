import numpy as np
rng=np.random.default_rng(954); d=24; I=np.eye(d); grid=np.array([0.1,1,10,100,10000]); out=[]
for n in [8,24,64]:
 for shift in [0,.5,1]:
  errors=[]
  for rep in range(300):
   B=np.linalg.qr(rng.normal(size=(d,3)))[0]; P=B@B.T; Q=I-P
   w=B@rng.normal(size=3)+shift*Q@rng.normal(size=d)/np.sqrt(7)
   X=rng.normal(size=(n,d)); y=X@w+rng.normal(size=n)*.2
   def fit(x,y,l): return np.linalg.solve(x.T@x+.1*P+l*Q,x.T@y)
   ws=np.array([fit(X,y,l) for l in grid]); scores=np.zeros(len(grid))
   for test in np.array_split(rng.permutation(n),4):
    tr=np.setdiff1d(np.arange(n),test)
    for j,l in enumerate(grid): scores[j]+=np.sum((X[test]@fit(X[tr],y[tr],l)-y[test])**2)
   e=np.sum((ws-w)**2,axis=1); errors.append([e[0],e[2],e[-1],e[np.argmin(scores)],e.min()])
  row=[n,shift,*np.mean(errors,axis=0)]; out.append(row); print(*[f'{v:.5f}' for v in row],flush=True)
np.savetxt('/mnt/data/nc954_results.csv',out,delimiter=',',header='n,shift,independent,fixed_soft,hard,cv_adaptive,oracle',comments='')
