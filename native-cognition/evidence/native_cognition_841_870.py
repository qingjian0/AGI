import numpy as np,json
from scipy.optimize import minimize_scalar
from pathlib import Path
rows=[]
for seed in range(60):
 for n in (16,32,128):
  for kind in ('periodic','product','outside'):
   r=np.random.default_rng(seed+1000*n); w=r.uniform(1.15,4.85); x=r.normal(size=(n,2)); q=r.normal(size=(512,2))*2
   def target(x):
    a,b=x.T; return .4*a-.2*b+(np.sin(w*a) if kind=='periodic' else b*np.sin(w*a) if kind=='product' else np.exp(-a*a)*np.tanh(b))
   y=target(x)+r.normal(0,.03,n); t=target(q)
   def base(x):
    a,b=x.T;return np.column_stack([np.ones(len(x)),a,b])
   def feat(x,f,m):
    a,b=x.T; z=np.sin(f*a);return np.column_stack([base(x),z*(b if m else 1),np.cos(f*a)*(b if m else 1)])
   def fit(A,y):return np.linalg.lstsq(A,y,rcond=1e-8)[0]
   def loss(f,m):
    A=feat(x,f,m);return np.mean((A@fit(A,y)-y)**2)
   grid=np.linspace(.5,6,23); cand=[(loss(f,m),f,m) for f in grid for m in (0,1)]; best=min(cand)
   refined=[]
   for _,f,m in sorted(cand)[:4]:
    opt=minimize_scalar(lambda z:loss(z,m),bounds=(max(.1,f-.25),f+.25),method='bounded');refined.append((opt.fun,opt.x,m))
   for name,choice in [('fixed',None),('grid',best),('continuous',min(refined))]:
    A,Q=(base(x),base(q)) if choice is None else (feat(x,choice[1],choice[2]),feat(q,choice[1],choice[2]));pred=Q@fit(A,y);rows.append(dict(seed=seed,n=n,kind=kind,method=name,mse=float(np.mean((pred-t)**2))))
Path(__file__).with_name('native_cognition_841_870_results.json').write_text(json.dumps(rows))
for n in (16,32,128):
 for k in ('periodic','product','outside'):
  print(n,k,*[round(np.mean([v['mse'] for v in rows if (v['n'],v['kind'],v['method'])==(n,k,m)]),6) for m in ('fixed','grid','continuous')])
