import numpy as np
from itertools import combinations
rng=np.random.default_rng(421)
# Full finite hypothesis class: all genuinely two-variable Boolean functions.
x=((np.arange(256)[:,None]>>np.arange(8))&1).astype(int)
H=[]
for i,j in combinations(range(8),2):
 for k in range(16):
  t=(k>>np.arange(4))&1
  if np.any(t[:2]!=t[2:]) and np.any(t[::2]!=t[1::2]): H.append(t[2*x[:,i]+x[:,j]])
H=np.unique(H,axis=0); print('hypotheses',len(H))
for budget in [4,8,12,16]:
 out=[]
 for trial in range(100):
  y=H[rng.integers(len(H))]; row=[]
  for active in [False,True]:
   v=H.copy(); available=np.ones(len(x),bool)
   for step in range(budget):
    if active:
     p=v.mean(0); score=p*(1-p); score[~available]=-1; q=int(score.argmax())
    else:q=rng.choice(np.flatnonzero(available))
    available[q]=False; v=v[v[:,q]==y[q]]
   pred=v.mean(0)>=.5; row.extend([np.mean(pred==y),len(v)==1,len(v)])
  out.append(row)
 print(budget,np.round(np.mean(out,0),4))
