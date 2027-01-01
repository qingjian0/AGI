import numpy as np
from scipy.stats import beta


def run():
    for p in (.05,.1,.2,.3):
        for m in (128,256,512,1024):
            rng=np.random.default_rng(2027)
            k=rng.binomial(m,2*p*(1-p),2000)
            u=np.nan_to_num(beta.ppf(.998,k+1,m-k),nan=1.)
            upper=(1-np.sqrt(np.maximum(0,1-2*u)))/2
            good=upper<.5
            h=np.ceil(np.log(93/.008)/np.log((1-upper[good])/upper[good]))
            e=1/(1+((1-p)/p)**h)
            cost=2*m+93*h*(1-2*e)/(1-2*p)
            print(p,m,round(good.mean(),4),round(cost.mean(),2))
if __name__=='__main__': run()

