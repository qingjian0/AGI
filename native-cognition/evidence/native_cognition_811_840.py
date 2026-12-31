import numpy as np,json
from pathlib import Path
P=Path(__file__).parent
# Fixed grammar, no task-specific candidate injection.
def features(x):
 a,b=x.T
 base=np.stack([a*0+1,a,b,a*b,a*a,b*b,np.sin(a),np.cos(b)],1)
 atoms=[a,b]+[f(k*z) for z in (a,b) for k in (1,2,3) for f in (np.sin,np.cos)]
 return np.column_stack([base,*atoms,*[u*v for i,u in enumerate(atoms) for v in atoms[i:]]])
def fit(X,y,Q,ids):
 A=X[:,ids];w=np.linalg.lstsq(np.vstack([A,.01*np.eye(len(ids))]),np.r_[y,np.zeros(len(ids))],rcond=None)[0];return Q[:,ids]@w

def select(X,y,V,v,validate):
 ids=list(range(8));best=ids.copy();err=np.mean((fit(X,y,V,ids)-v)**2);norm=np.linalg.norm(X,axis=0)+1e-9
 for _ in range(5):
  r=y-fit(X,y,X,ids);score=abs(X.T@r)/norm;score[ids]=-1;j=int(score.argmax());ids.append(j)
  e=np.mean((fit(X,y,V,ids)-v)**2)
  if e<err:best=ids.copy();err=e
 return best if validate else ids
rows=[]
for seed in range(60):
 for n in (16,32,128):
  for kind in ('known','composite','outside'):
   rng=np.random.default_rng(seed+1000*n);w=rng.normal(size=8)*(rng.random(8)<.35)
   def target(x):
    a,b=x.T;return features(x)[:,:8]@w+ (0 if kind=='known' else np.sin(2*a)*b if kind=='composite' else np.exp(-a*a)*np.tanh(b))
   x=rng.normal(size=(n,2));q=rng.normal(size=(512,2))*2;y=target(x)+rng.normal(0,.03,n);t=target(q);X=features(x);Q=features(q);k=n*3//4
   methods={'fixed':fit(X,y,Q,list(range(8))),'dense':fit(X,y,Q,list(range(X.shape[1]))),'residual':fit(X,y,Q,select(X,y,X,y,False)),'validated':fit(X,y,Q,select(X[:k],y[:k],X[k:],y[k:],True))}
   for name,p in methods.items():rows.append(dict(seed=seed,n=n,kind=kind,method=name,mse=float(np.mean((p-t)**2))))
(P/'native_cognition_811_840_results.json').write_text(json.dumps(rows))
for n in (16,32,128):
 for kind in ('known','composite','outside'):
  print(n,kind,*[round(np.mean([r['mse'] for r in rows if (r['n'],r['kind'],r['method'])==(n,kind,m)]),5) for m in ('fixed','dense','residual','validated')])
print('dictionary',features(np.zeros((1,2))).shape[1], 'records',len(rows))
