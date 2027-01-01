from itertools import combinations

import numpy as np


def run():
    d=8
    x=((np.arange(256)[:,None]>>np.arange(d))&1).astype(np.uint8)
    terms=[c for k in range(4) for c in combinations(range(d),k)]
    A=np.stack([np.prod(x[:,c],axis=1) for c in terms],axis=1).astype(np.uint8)
    for n in (32,64,96,128,192):
        exact=rankfull=0
        for seed in range(100):
            rng=np.random.default_rng(seed); w=np.zeros(len(terms),dtype=np.uint8); w[rng.choice(len(terms),8,replace=False)]=1
            y=A@w%2; ids=rng.choice(256,n,replace=False)
            M=np.column_stack((A[ids],y[ids])); piv=[]; r=0
            for j in range(len(terms)):
                p=np.flatnonzero(M[r:,j])
                if not len(p): continue
                p=p[0]+r; M[[r,p]]=M[[p,r]]; mask=M[:,j].astype(bool); mask[r]=False; M[mask]^=M[r]; piv.append(j); r+=1
                if r==n: break
            v=np.zeros_like(w); v[piv]=M[:r,-1]; exact+=np.array_equal(A@v%2,y); rankfull+=r==len(terms)
        print(n,exact,rankfull)
if __name__=='__main__': run()
