from itertools import combinations, product

import numpy as np


def run():
    x=np.array(list(product(range(2),repeat=8)),dtype=np.uint8)
    triples=list(combinations(range(8),3))
    idx=np.array([x[:,a]*4+x[:,b]*2+x[:,c] for a,b,c in triples])
    tables=np.arange(256,dtype=np.uint16)
    pred=((tables[None,:,None]>>idx[:,None,:])&1).astype(np.uint8).reshape(-1,256)
    valid=np.array([all(any((t>>i&1)!=(t>>(i^b)&1) for i in range(8)) for b in (1,2,4)) for t in range(256)])
    for n in (8,16,32,64,128):
        unique=correct=0
        for seed in range(100):
            rng=np.random.default_rng(seed)
            target=256*rng.integers(len(triples))+rng.choice(np.flatnonzero(valid))
            y=pred[target]; sample=rng.choice(256,n,replace=False)
            candidates=np.flatnonzero(np.all(pred[:,sample]==y[sample],axis=1))
            unique+=len(candidates)==1
            correct+=np.array_equal(pred[candidates[0]],y)
        print(n,unique,correct)
if __name__=='__main__': run()
