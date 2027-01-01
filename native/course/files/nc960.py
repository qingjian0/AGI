import numpy as np
from scipy.stats import f
rng=np.random.default_rng(960)
N=4000;m=12;r=5
x=np.linspace(-1,1,m); h=x; delta=.5*np.sin(5*x)
def sample(kind,unknown):
 s=.35
 if kind=='normal': e=rng.normal(size=(N,m,r))*s
 elif kind=='heavy': e=rng.standard_t(3,size=(N,m,r))*s/np.sqrt(3)
 elif kind=='hetero': e=rng.normal(size=(N,m,r))*s*(.3+1.4*abs(x))[None,:,None]
 else:
  e=rng.normal(size=(N,m,r))*s; e+= (rng.random(e.shape)<.05)*rng.normal(size=e.shape)*3
 return e+unknown*delta[None,:,None]
def stats(z):
 mean=z.mean(2); v=z.var(2,ddof=1); classic=r*(mean**2).mean(1)/v.mean(1)
 # independent sign flips at observation level under symmetric null; use bounded score
 scale=np.median(abs(z),axis=(1,2))+.00001
 a=np.tanh(z/scale[:,None,None]); robust=(a.sum(2)**2).sum(1)/(a*a).sum((1,2))
 return classic,robust
print('noise,classic_false,robust_false,classic_detect,robust_detect')
for k in ['normal','heavy','hetero','outliers']:
 cal=stats(sample(k,0)); thresholds=[f.ppf(.95,m,m*(r-1)),np.quantile(cal[1],.95)]
 null=stats(sample(k,0)); alt=stats(sample(k,1)); print(k,*[round(float((a>t).mean()),4) for a,t in zip(null,thresholds)],*[round(float((a>t).mean()),4) for a,t in zip(alt,thresholds)],sep=',')
