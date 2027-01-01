import numpy as np
from numpy.polynomial.hermite import hermgauss
x=np.linspace(-1,1,81)
F=np.array([x*x,x**3,x**4,np.abs(x)**2.5])
z,w=hermgauss(12); w=w/np.sqrt(np.pi)
def run(seed,mode,ood,sigma):
 r=np.random.default_rng(seed); k=r.integers(3); truth=F[3 if ood else k]; p=np.ones(3)/3; errors=[]
 for t in range(6):
  if mode=='random': j=r.integers(len(x))
  elif mode=='variance': j=np.argmax(p@F[:3]**2-(p@F[:3])**2)
  else:
   mu=F[:3].T; y=mu[:,:,None]+np.sqrt(2)*sigma*z
   ll=-(y[:,:,:,None]-mu[:,None,None,:])**2/(2*sigma**2)
   mix=np.log(np.maximum(np.exp(ll)@p,1e-300))
   j=np.argmax(np.sum(((-z*z-mix)*w).sum(2)*p,axis=1))
  y=truth[j]+r.normal(0,sigma); ll=-(y-F[:3,j])**2/(2*sigma**2); p*=np.exp(ll-ll.max()); p/=p.sum()
  errors.append(p.argmax()==k)
 # independent audit, equal budget
 idx=r.integers(len(x),size=20); y=truth[idx]+r.normal(0,sigma,20)
 reject=np.sum(((y-F[p.argmax(),idx])/sigma)**2)>37.566
 return [*errors,p.max()>.95,reject]
if __name__=='__main__':
 for sigma in [.08,.2]:
  for ood in [False,True]:
   for mode in ['random','variance','information']:
    a=np.mean([run(i,mode,ood,sigma) for i in range(500)],axis=0)
    print(sigma,ood,mode,np.round(a*100,2))
