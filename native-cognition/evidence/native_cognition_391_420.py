import numpy as np
from itertools import combinations
rng=np.random.default_rng(391)
# Learn an arbitrary binary truth table and variable pair from observations.
# Compare to restricted signed parity and a linear least-squares baseline.
pairs=np.array(list(combinations(range(12),2)))
for n in (16,32,64,128):
 scores=[]
 for trial in range(100):
  x=rng.integers(0,2,(n,12)); t=rng.integers(0,2,(2048,12)); pair=pairs[rng.integers(len(pairs))]; table=rng.integers(0,2,4)
  while not (np.any(table[:2]!=table[2:]) and np.any(table[::2]!=table[1::2])): table=rng.integers(0,2,4)
  y=table[2*x[:,pair[0]]+x[:,pair[1]]]; z=table[2*t[:,pair[0]]+t[:,pair[1]]]
  a=2*x[:,pairs[:,0]]+x[:,pairs[:,1]]; b=2*t[:,pairs[:,0]]+t[:,pairs[:,1]]
  counts=np.stack([(a==j).sum(0) for j in range(4)],1); ones=np.stack([((a==j)*y[:,None]).sum(0) for j in range(4)],1)
  learned=(2*ones>counts).astype(int); err=np.minimum(ones,counts-ones).sum(1); i=err.argmin()
  parity=a%2 ^ (a//2); pe=(parity!=y[:,None]).sum(0); p=np.minimum(pe,n-pe).argmin(); pred=(b[:,p]%2 ^ (b[:,p]//2)) ^ int(pe[p]>n/2)
  w=np.linalg.lstsq(np.c_[np.ones(n),x],y,rcond=None)[0]; linear=np.c_[np.ones(len(t)),t]@w>=.5
  scores.append([np.mean(linear==z),np.mean(pred==z),np.mean(learned[i,b[:,i]]==z),np.array_equal(pairs[i],pair)])
 print(n,np.round(np.mean(scores,0),5))
