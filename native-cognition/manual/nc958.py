import numpy as np
from scipy.stats import chi2
rng=np.random.default_rng(958)
x=np.linspace(-1,1,41); F=np.array([x,-x,x*x,-x*x,np.sin(3*x),-np.sin(3*x)])
N=4000; rows=np.arange(N)
print('noise unknown policy reject_rate mse accepted_wrong_high_conf')
for noise in [.1,.4,.8]:
 for unknown in [False,True]:
  truth=rng.integers(6,size=N); Y=F[truth] if not unknown else np.cos(5*x)[None,:]*rng.choice([-1,1],(N,1)); eps=rng.normal(0,noise,(N,12))
  for mode in ['random','active','audit']:
   logp=np.zeros((N,6)); rss=np.zeros_like(logp); used=np.zeros((N,41),bool)
   for t in range(12):
    p=np.exp(logp-logp.max(1,keepdims=True)); p/=p.sum(1,keepdims=True)
    score=p@(F**2)-(p@F)**2
    if mode=='random' or (mode=='audit' and t%2==1): score=rng.random(score.shape)
    a=np.argmax(np.where(used,-np.inf,score),axis=1); used[rows,a]=True
    y=Y[rows,a]+eps[:,t]; r=(y[:,None]-F[:,a].T)**2/noise**2; logp-=r/2; rss+=r
   p=np.exp(logp-logp.max(1,keepdims=True)); p/=p.sum(1,keepdims=True)
   reject=rss.min(1)>chi2.ppf(.95,12)
   wrong=np.ones(N,bool) if unknown else p.argmax(1)!=truth
   print(noise,unknown,mode,*[round(v,5) for v in [reject.mean(),np.mean((p@F-Y)**2),np.mean(~reject & wrong & (p.max(1)>.95))]])
