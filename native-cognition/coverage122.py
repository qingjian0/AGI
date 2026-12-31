"""Exact identification under a known grammar and uniformly chosen observed rows."""
import itertools
import numpy as np
from native_cognition_122 import make_data
m=np.array([x for x,_ in make_data()],dtype=np.uint16)
assert len(m)==len(set(m))==456
print("rows subsets unique_fraction uniform_prior_optimal_accuracy worst_unique best_unique")
for k in range(17):
 unique=[]; acc=[]
 for s in itertools.combinations(range(16),k):
  _,counts=np.unique(m & sum(1<<i for i in s),return_counts=True)
  unique.append(np.count_nonzero(counts==1))
  acc.append(len(counts))
 print(k,len(unique),*(round(x/len(m),6) for x in (np.mean(unique),np.mean(acc),min(unique),max(unique))))
good=[]
for i,j in itertools.combinations(range(16),2):
 if len(set(m & (65535^(1<<i)^(1<<j))))==456:good.append((i,j))
print('successful omissions',len(good),good)
