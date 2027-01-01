import numpy as np
from itertools import product
ops=[np.sin,np.cos,lambda x:x*x,lambda x:x*x*x]
words=list(product(range(4),repeat=3)); x=np.linspace(-.9,.9,41); xt=np.linspace(-1.2,1.2,101)
def evaluate(w,x):
 for i in w:x=ops[i](x)
 return x
F=np.array([evaluate(w,x) for w in words]); T=np.array([evaluate(w,xt) for w in words]); n=len(words); budget=8
# Two task distributions with disjoint favored prefixes. Feedback is only the observed noisy function.
P=np.array([.72 if w[0]==0 else .28/3 for w in words])/16
Q=np.array([.72 if w[0]==3 else .28/3 for w in words])/16
names=['fixed','random','historical','adaptive']; scores=np.zeros((2,4,3)); seeds=100; tasks=100
for seed in range(seeds):
 r=np.random.default_rng(seed); counts=np.ones(n)
 for _ in range(200):
  k=r.choice(n,p=P); y=F[k]+r.normal(0,.01,len(x)); j=np.argmin(np.mean((F-y)**2,axis=1)); counts[j]+=1
 historical=counts.copy(); adaptive=counts.copy()
 for phase,p in enumerate([P,Q]):
  for _ in range(tasks):
   k=r.choice(n,p=p); y=F[k]+r.normal(0,.01,len(x))
   orders=[np.arange(n),r.permutation(n),np.argsort(-historical,kind='stable'),np.argsort(-(adaptive+r.random(n)*2))]
   for m,order in enumerate(orders):
    # Reserve two random candidates for exploration in adaptive method.
    cand=order[:budget] if m!=3 else np.r_[order[:6],r.choice(order[6:],2,replace=False)]
    loss=np.mean((F[cand]-y)**2,axis=1); j=cand[np.argmin(loss)]; mse=np.mean((T[j]-T[k])**2); success=mse<1e-12
    scores[phase,m]+=[success,mse,loss.min()]
    if m==3:
     adaptive=1+.97*(adaptive-1)
     if loss.min()<.0002:adaptive[j]+=3
print('100 seeds; 200 source tasks/seed (full search); 100 target tasks per phase/seed; 64 candidates; 8 evaluations per target strategy; noise sd=.01')
for phase in range(2):
 print('phase',phase)
 for name,s in zip(names,scores[phase]/(seeds*tasks)):print(name, 'exact functional match %.3f%%; OOD MSE %.8f; train MSE %.8f'%(100*s[0],s[1],s[2]))
