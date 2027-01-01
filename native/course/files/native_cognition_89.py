import numpy as np
from itertools import product
# Learn elementary affine maps from noisy observations; compose them without task labels.
def run(seed):
 r=np.random.default_rng(seed); primitives=np.array([[2,1],[-1,3],[.5,-2],[1,4.]])
 x=r.uniform(-2,2,64); X=np.c_[x,np.ones(64)]
 learned=np.array([np.linalg.lstsq(X,X@p+r.normal(0,.05,64),rcond=None)[0] for p in primitives])
 def compose(bank,ids):
  a,b=1.,0.
  for i in ids:
   c,d=bank[i]; a,b=c*a,c*b+d
  return [a,b]
 ids=list(product(range(4),repeat=2))+list(product(range(4),repeat=3))
 bank=np.array([compose(learned,i) for i in ids]); truth=np.array([compose(primitives,i) for i in ids]); out=[]
 for novel in (False,True):
  for n in (2,4,8,16):
   rows=[]
   for j in range(100):
    p=truth[r.integers(len(truth))].copy()
    if novel:p+=r.normal(0,1.5,2)
    x=r.uniform(-2,2,n); X=np.c_[x,np.ones(n)]; y=X@p+r.normal(0,.15,n)
    base=np.linalg.solve(X.T@X+.1*np.eye(2),X.T@y)
    scores=((X@bank.T-y[:,None])**2).sum(0); k=scores.argmin(); fixed=bank[k]
    # Compare candidate posterior scores with a continuous ridge fallback; fixed penalty set before evaluation.
    adaptive=fixed if scores[k]<=((X@base-y)**2).sum()+.09 else base
    z=np.linspace(-4,4,101); Z=np.c_[z,np.ones(101)]
    rows.append([*[np.mean((Z@(q-p))**2) for q in (base,fixed,adaptive)],float(adaptive is base)])
   out.append(np.mean(rows,0))
 return out
if __name__=='__main__':
 a=np.mean([run(s) for s in range(30)],0)
 print('30 seeds, 100 tasks per condition per seed; test MSE ridge / composition / adaptive; fallback fraction')
 for i,row in enumerate(a):print('novel' if i>=4 else 'shared', [2,4,8,16][i%4], *[f'{v:.6f}' for v in row])
