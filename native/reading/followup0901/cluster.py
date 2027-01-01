"""Fixed 60 observations. Independent batches, correlated repeats."""
import csv
import numpy as np
from scipy.stats import t
with open('cluster.csv','w') as f:
 out=csv.writer(f,lineterminator='\n')
 out.writerow(['rho','batches','repeats','signal','naive','batch','batch_low','batch_high'])
 for rho in (0,.3,.6,.9):
  for b in (3,6,12,30,60):
   r=60//b
   rng=np.random.default_rng(901000+100*b+int(10*rho))
   z=np.sqrt(rho)*rng.normal(size=(10000,b,1))+np.sqrt(1-rho)*rng.normal(size=(10000,b,r))
   for mu in (0,.4):
    def rate(x):
     n=x.shape[1]
     score=(x.mean(1)+mu)*np.sqrt(n)/x.std(1,ddof=1)
     return np.mean(abs(score)>t.ppf(.975,n-1))
    p=rate(z.mean(2))
    h=1.96*np.sqrt(p*(1-p)/len(z))
    out.writerow([rho,b,r,mu,rate(z.reshape(len(z),60)),p,p-h,p+h])
