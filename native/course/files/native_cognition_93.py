import numpy as np
from scipy.special import logsumexp
rng=np.random.default_rng(93)
x=np.linspace(-2,2,41)
known=np.array([x*x,x**3,x**4]); unknown=np.array([abs(x)**p for p in [1.5,2.3,2.5,3.5]])
# Unknown proxy mixture deliberately excludes exact test exponents.
proxy=np.array([abs(x)**p for p in [1.2,1.8,2.2,2.8,3.2,3.8]])
mu=np.vstack([known,proxy]); prior=np.array([.3]*3+[.1/6]*6)
N=500; steps=6
for noise in [.2,.8]:
 for world in ['known','unknown']:
  truth=known if world=='known' else unknown
  ids=rng.integers(len(truth),size=N); obs=rng.normal(0,noise,(N,steps)); random=rng.integers(len(x),size=(N,steps))
  for method in ['closed','open','open_audit']:
   m=known if method=='closed' else mu; p=np.tile(np.ones(3)/3 if method=='closed' else prior,(N,1)); used=np.zeros((N,len(x)),bool)
   for t in range(steps):
    mean=p@m; var=p@(m*m)-mean**2
    if method=='open_audit' and t%2==1:
     # Seek points where the unknown proxy and known mixture disagree.
     pk=p[:,:3]; pu=p[:,3:]; a=pk@known/np.maximum(pk.sum(1)[:,None],1e-30); b=pu@proxy/np.maximum(pu.sum(1)[:,None],1e-30); var=(a-b)**2
    j=np.argmax(np.where(used,-np.inf,var),axis=1); used[np.arange(N),j]=True
    y=truth[ids,j]+obs[:,t]; lp=np.log(np.maximum(p,1e-300))-.5*((y[:,None]-m[:,j].T)/noise)**2; p=np.exp(lp-logsumexp(lp,axis=1,keepdims=True))
   u=p[:,3:].sum(1); reject=u>.5; confident=p[:,:3].max(1)>.95
   correct=(p[:,:3].argmax(1)==ids)&~reject if world=='known' else reject
   print(f'{noise:.1f} {world:7} {method:10} correct_or_reject={correct.mean()*100:5.1f}% reject={reject.mean()*100:5.1f}% confident_known={confident.mean()*100:5.1f}%')
