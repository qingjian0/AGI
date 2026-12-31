import numpy as np
rng=np.random.default_rng(953)
d,r=24,3
for n in (8,24,64):
 for shift in (0,.5,1):
  losses=[]
  for seed in range(10):
   B=np.linalg.qr(rng.normal(size=(d,r)))[0]; Q=np.linalg.qr(np.column_stack([B,rng.normal(size=(d,r))]))[0][:,r:]
   W=[]
   for _ in range(80):
    X=rng.normal(size=(64,d)); y=X@B@rng.normal(size=r)+rng.normal(size=64)*.2
    W.append(np.linalg.lstsq(X,y,rcond=None)[0])
   U=np.linalg.svd(np.array(W),full_matrices=False)[2][:r].T
   P=U@U.T
   for _ in range(100):
    w=np.sqrt(1-shift**2)*B@rng.normal(size=r)+shift*Q@rng.normal(size=r)
    X=rng.normal(size=(n,d)); y=X@w+rng.normal(size=n)*.2
    ws=np.linalg.solve(X.T@X+np.eye(d)*.2,X.T@y)
    wt=U@np.linalg.solve(U.T@X.T@X@U+np.eye(r)*.2,U.T@X.T@y)
    wh=np.linalg.solve(X.T@X+.2*P+4*(np.eye(d)-P),X.T@y)
    losses.append([np.sum((v-w)**2) for v in (ws,wt,wh)])
  print(n,shift,*np.round(np.mean(losses,axis=0),5))
