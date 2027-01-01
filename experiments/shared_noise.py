import numpy as np
from scipy.stats import beta


def run():
    for p in (.05,.1,.2,.3):
        rng=np.random.default_rng(2027); N=2000; D=93
        m=512; disagreements=rng.binomial(m,2*p*(1-p),size=N)
        u=beta.ppf(.998,disagreements+1,m-disagreements)
        u=np.nan_to_num(u,nan=1.)
        upper=(1-np.sqrt(np.maximum(0,1-2*u)))/2
        s=np.zeros((N,D),dtype=np.int32); cost=np.zeros(N,dtype=np.int32)
        h=np.ceil(np.log(D/.008)/np.log((1-np.minimum(upper,.499))/np.minimum(upper,.499))).astype(int)
        active=np.ones_like(s,dtype=bool)
        for n in range(1,100001):
            cost+=active.sum(axis=1); s+=active*np.where(rng.random(s.shape)<p,-1,1)
            bound=np.where(upper<.5,h,np.sqrt(2*n*np.log(2*D*n*(n+1)/.008)))
            active &= abs(s)<bound[:,None]
            if not active.any(): break
        print(p, int(((s>0).all(axis=1)&~active.any(axis=1)).sum()),float(cost.mean()+2*m),int(active.sum()),flush=True)
if __name__=='__main__': run()
