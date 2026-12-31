import numpy as np
rng=np.random.default_rng(957)
x=np.linspace(-1,1,41)
F=np.array([x,-x,x*x,-x*x,np.sin(3*x),-np.sin(3*x)])
N=3000
for noise in [.1,.4,.8]:
 for unknown in [False,True]:
  truth=rng.integers(6,size=N); Y=F[truth].copy() if not unknown else np.cos(5*x)[None,:]*rng.choice([-1,1],(N,1))
  eps=rng.normal(0,noise,(N,12)); rows=np.arange(N)
  for mode in ['random','active','mixed']:
   p=np.full((N,6),1/6); used=np.zeros((N,41),bool)
   for t in range(12):
    v=p@(F**2)-(p@F)**2
    score=rng.random(v.shape) if mode=='random' or (mode=='mixed' and t%3==0) else v
    a=np.argmax(np.where(used,-np.inf,score),axis=1); used[rows,a]=True
    y=Y[rows,a]+eps[:,t]; ll=-(y[:,None]-F[:,a].T)**2/(2*noise**2)
    p*=np.exp(ll-ll.max(1,keepdims=True)); p/=p.sum(1,keepdims=True)
    if t in [3,11]:
     mse=np.mean((p@F-Y)**2); acc=np.mean(p.argmax(1)==truth) if not unknown else float('nan'); conf=np.mean(p.max(1)>.95)
     print(noise,unknown,mode,t+1,round(mse,5),round(acc,4),round(conf,4))
