import numpy as np
from scipy.stats import f,chi2
rng=np.random.default_rng(959)
N=4000
x=np.linspace(-1,1,8)
H=np.array([x,-x,x*x,np.sin(3*x)])
print('noise unknown naive oracle repeat_test')
for s in [.1,.4,.8]:
 for unknown in [False,True]:
  truth=np.cos(4*x)[None,:] if unknown else H[rng.integers(4,size=N)]
  y=truth[:,None,:]+rng.normal(0,s,(N,3,8))
  mean=y.mean(1)
  rss=((mean[:,None,:]-H[None,:,:])**2).sum(2).min(1)*3
  total=((y[:,None,:,:]-H[None,:,None,:])**2).sum((2,3)).min(1)
  within=((y-mean[:,None,:])**2).sum((1,2))/16
  naive=total/24
  print(s,unknown,*np.round([np.mean(total/naive>chi2.ppf(.95,24)),np.mean(total/s**2>chi2.ppf(.95,24)),np.mean((rss/8)/within>f.ppf(.95,8,16))],5))
