import numpy as np,json
from pathlib import Path
rows=[]
for seed in range(60):
 r=np.random.default_rng(seed)
 for n in (32,128,512):
  x=r.normal(size=(n,4)); z=r.normal(size=(512,4))*2
  def features(x): return np.c_[np.ones(len(x)),x,x[:,0]*x[:,1],np.sin(2*x[:,2]),x[:,3]**2]
  F,T=features(x),features(z); B=F[:,:5]
  for kind in ('stationary','novel','mixed'):
   w=r.normal(size=8); w[5:]*=kind!='stationary'; w[:5]*=kind!='novel'; y=F@w+r.normal(0,.03,n); target=T@w
   for k in (8,16,32):
    ids=r.choice(n,k,replace=False); R=F[ids]; v=y[ids]; I=np.eye(8)
    def fit(A,b): return np.linalg.solve(A.T@A+.01*np.eye(A.shape[1]),A.T@b)
    # Consistent PSD augmented moments: shrink replay cross block by congruence, then use joint Schur complement.
    # Alternative: use old model as a prior with uncertainty controlled by replay residual.
    old=fit(B,y); prior=np.r_[old,np.zeros(3)]
    A=R.T@R; b=R.T@v
    # old marginal cannot be used as conditional coefficient prior under omitted variable bias.
    # Match old marginal via replay estimate of projection of novel features onto old.
    C=fit(R[:,:5],R[:,5:]); D=np.c_[np.eye(5),C]; H=B.T@B/n
    # constrain D w to old marginal, using PSD penalty; strength bounded by replay size.
    methods={'replay':fit(R,v),'prior':np.linalg.solve(A+.01*I+np.diag([1.]*5+[0.]*3),b+prior),'consistent':np.linalg.solve(A+.01*I+k*D.T@H@D,b+k*D.T@H@old),'full':fit(F,y)}
    for name,p in methods.items(): rows.append(dict(seed=seed,n=n,kind=kind,k=k,method=name,mse=float(np.mean((T@p-target)**2))))
Path(__file__).with_name('native_cognition_901_930_results.json').write_text(json.dumps(rows))
for k in (8,16,32):
 for kind in ('stationary','novel','mixed'):
  print(k,kind,*[round(np.mean([a['mse'] for a in rows if a['n']==128 and a['k']==k and a['kind']==kind and a['method']==m]),6) for m in ('replay','prior','consistent','full')])
print(len(rows))
