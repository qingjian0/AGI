import numpy as np
from scipy.stats import f
import csv
critical=f.ppf(.95,3,8)
with open('gate.csv','w') as file:
 out=csv.writer(file,lineterminator='\n')
 out.writerow(['noise','shift','amplitude','accept','old_mse','replay_mse','gate_mse','median_gate','delta_low','delta_high'])
 for sigma in [.03,.3]:
  for shift in ['matched','outside']:
   for amp in [0,.1,1]:
    data=[]
    for seed in range(600):
     rng=np.random.default_rng(seed+801000)
     x=rng.normal(size=(384,4))
     B=np.c_[np.ones(len(x)),x]
     F=np.c_[B,x[:,0]*x[:,1],np.sin(2*x[:,2]),x[:,3]**2]
     w=rng.normal(size=8)
     t=B@w[:5]+amp*(F[:,5:]@w[5:] if shift=='matched' else np.tanh(x[:,0])*np.sin(x[:,1]))
     y=t[:128]+sigma*rng.normal(size=128)
     def fit(A,n):
      return A@np.linalg.lstsq(A[:n],y[:n],rcond=None)[0]
     old=fit(B,128)
     full=fit(F,16)
     rss=lambda p:np.sum((p[:16]-y[:16])**2)
     accept=(rss(fit(B,16))-rss(full))*8>3*rss(full)*critical
     err=lambda p:np.mean((p[128:]-t[128:])**2)
     data.append([accept,err(old),err(full),err(full if accept else old)])
    z=np.array(data); d=z[:,3]-z[:,2]; h=1.96*d.std(ddof=1)/np.sqrt(len(d))
    out.writerow([sigma,shift,amp,*z.mean(0),np.median(z[:,3]),d.mean()-h,d.mean()+h])
