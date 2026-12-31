import numpy as np
from scipy.optimize import minimize_scalar
import json
rng=np.random.default_rng(952)
rows=[]
for family in ['exp','sin','mixed']:
 for noise in [.05,.3]:
  for n in [16,64]:
   scores=[]
   for _ in range(100):
    x=rng.uniform(-1,1,n); z=np.linspace(-2,2,256); w=rng.uniform(.5,2.5); a=rng.uniform(.5,1.5); b=rng.uniform(-1,1)
    f=lambda t: b+a*(np.exp(w*t) if family=='exp' else np.sin(w*t) if family=='sin' else np.exp(w*t)+np.sin(3*t))
    y=f(x)+rng.normal(0,noise,n)
    def fit(g):
     X=g(x); c=np.linalg.lstsq(X,y,rcond=None)[0]; return np.mean((X@c-y)**2),np.mean((g(z)@c-f(z))**2)
    poly=lambda t: np.column_stack([t**i for i in range(4)])
    fixed=[poly,lambda t:np.column_stack([np.ones_like(t),np.exp(t)]),lambda t:np.column_stack([np.ones_like(t),np.sin(t)])]
    def basis(t,k,typ): return np.column_stack([np.ones_like(t),np.exp(k*t) if typ==0 else np.sin(k*t)])
    cand=[]
    for typ in range(2):
     grid=np.linspace(.2,4,25); k=min(grid,key=lambda k:fit(lambda t:basis(t,k,typ))[0]); r=minimize_scalar(lambda k:fit(lambda t:basis(t,k,typ))[0],bounds=(max(.1,k-.2),k+.2),method='bounded'); cand.append(fit(lambda t:basis(t,r.x,typ)))
    scores.append([fit(poly)[1],min(map(fit,fixed),key=lambda p:p[0])[1],min(cand,key=lambda p:p[0])[1]])
   rows.append(dict(family=family,noise=noise,n=n,mse=np.mean(scores,axis=0).tolist()))
print(json.dumps(rows,indent=2))
