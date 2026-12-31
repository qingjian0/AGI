import numpy as np,json
from pathlib import Path
rows=[]
for seed in range(60):
 r=np.random.default_rng(seed)
 for n in (32,128,512):
  x=r.normal(size=(n,4)); z=r.normal(size=(512,4))*2
  def base(x): return np.c_[np.ones(len(x)),x]
  def full(x): return np.c_[base(x),x[:,0]*x[:,1],np.sin(2*x[:,2]),x[:,3]**2]
  for kind in ('stationary','novel','mixed'):
   w=r.normal(size=8); w[5:]*=kind!='stationary'; w[:5]*=kind!='novel'
   y=full(x)@w+r.normal(0,.03,n); target=full(z)@w
   for k in (8,16,32):
    ids=r.choice(n,min(k,n),replace=False); B=base(x); F=full(x); T=full(z)
    def fit(a,b): return np.linalg.solve(a.T@a+.01*np.eye(a.shape[1]),a.T@b)
    old=fit(B,y); replay=fit(F[ids],y[ids]); exact=fit(F,y)
    # Retain exact old moments, estimate missing cross moments by uniform replay.
    A=F[ids].T@F[ids]*n/len(ids); b=F[ids].T@y[ids]*n/len(ids); A[:5,:5]=B.T@B; b[:5]=B.T@y
    # PSD projection is necessary because hybrid moments need not be consistent.
    eig,U=np.linalg.eigh(A); hybrid=np.linalg.solve((U*np.maximum(eig,.01))@U.T+.01*np.eye(8),b)
    for name,p in [('old',base(z)@old),('replay',T@replay),('hybrid',T@hybrid),('full',T@exact)]: rows.append(dict(seed=seed,n=n,kind=kind,k=k,method=name,mse=float(np.mean((p-target)**2))))
p=Path(__file__).with_name('native_cognition_871_900_results.json');p.write_text(json.dumps(rows))
for k in (8,16,32):
 for kind in ('stationary','novel','mixed'):
  print(k,kind,*[round(np.mean([a['mse'] for a in rows if a['n']==128 and a['k']==k and a['kind']==kind and a['method']==m]),5) for m in ('old','replay','hybrid','full')])
print(len(rows))
