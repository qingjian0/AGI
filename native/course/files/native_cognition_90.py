import numpy as np
# Bayesian linear regression with a deliberately misspecified model in one environment.
def run(seed,kind,policy):
 r=np.random.default_rng(seed); grid=np.linspace(-2,2,81); test=np.linspace(-2,2,201)
 w=r.normal(size=3); truth=lambda x:w[0]+w[1]*x+w[2]*x*x+(1.5*np.sin(4*x) if kind else 0)
 obs=truth(grid)+r.normal(0,.15,len(grid)); F=lambda x:np.stack([np.ones_like(x),x,x*x],1)
 X=F(grid); T=F(test); ids=[39,41]; remaining=set(range(81))-set(ids)
 def fit():
  A=X[ids]; C=np.linalg.inv(np.eye(3)+A.T@A/.15**2); m=C@A.T@obs[ids]/.15**2; return m,C
 for k in range(10):
  m,C=fit(); avail=np.array(sorted(remaining)); v=np.einsum('ij,jk,ik->i',X[avail],C,X[avail]);
  if policy=='random': j=r.choice(avail)
  elif policy=='variance': j=avail[np.argmax(v)]
  else: j=avail[np.argmax(np.min(abs(grid[avail,None]-grid[ids]),axis=1))]
  ids.append(j); remaining.remove(j)
 m,C=fit(); pred=T@m; sd=np.sqrt(np.einsum('ij,jk,ik->i',T,C,T)); err=pred-truth(test)
 # independent audit, not used for fitting
 audit=r.uniform(-2,2,12); A=F(audit); residual=truth(audit)+r.normal(0,.15,12)-A@m; s=np.sqrt(.15**2+np.einsum('ij,jk,ik->i',A,C,A)); alarm=np.mean((residual/s)**2)>3
 return np.mean(err**2),np.mean(abs(err)<=1.96*sd),alarm
if __name__=='__main__':
 for kind in (0,1):
  for policy in ('random','variance','coverage'):
   a=np.array([run(9000+i,kind,policy) for i in range(300)])
   print(kind,policy,*np.round(a.mean(0),5))
