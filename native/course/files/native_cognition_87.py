import numpy as np
# Fit a shared invariant x^2+(y-f(x))^2 using trajectory constancy only.
def data(r,n,lo,hi,c):
 a=r.uniform(lo,hi,(n,1)); t=r.uniform(0,6.28,(n,1))+np.arange(48)*.31
 x=a*np.cos(t); y=a*np.sin(t)+c[0]*x+c[1]*x*x+c[2]*x**3
 return x+r.normal(0,.005,x.shape),y+r.normal(0,.005,y.shape)
def score(x,y,c):
 p=x*x+(y-c[0]*x-c[1]*x*x-c[2]*x**3)**2
 return p.var(1).mean()/max(p.var(),1e-15)
def fit(x,y,k):
 # Linear regression on expanded invariant: x²+y² + sum a_i x^i y + sum b_j x^j.
 F=np.stack([x**i*y for i in range(1,k+1)]+[x**j for j in range(2,2*k+1)],-1)
 F=F-F.mean(1,keepdims=True); z=x*x+y*y; z=z-z.mean(1,keepdims=True)
 w=np.linalg.lstsq(F.reshape(-1,F.shape[-1]),-z.ravel(),rcond=None)[0]
 c=np.zeros(3); c[:k]=-w[:k]/2
 return c
if __name__=='__main__':
 for truth in ([0,1,0],[.7,-.8,.3],[0,0,0]):
  rows=[]
  for s in range(30):
   r=np.random.default_rng(s); x,y=data(r,40,.3,1.3,truth); a,b=data(r,100,1.4,2,truth)
   cs=[np.zeros(3)]+[fit(x,y,k) for k in (1,2,3)]
   # independent validation selects complexity; penalty fixed before testing
   u,v=data(r,40,.3,1.3,truth)
   j=min(range(4),key=lambda j:score(u,v,cs[j])+.0005*j)
   rows.append([*[100*score(a,b,c) for c in cs],100*score(a,b,cs[j]),j,*cs[j]])
  print('truth',truth,'mean OOD variance ratios %, selected degree, coefficients',np.mean(rows,0).round(5))
