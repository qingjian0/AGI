import numpy as np
x=np.linspace(-1,1,81); z=np.linspace(-1.5,1.5,201)
ops={'sq':lambda x:x*x,'sin':np.sin,'cos':np.cos,'cube':lambda x:x**3}
def make(depth):
 d={'x':lambda x:x}; frontier=d.copy()
 for _ in range(depth):
  frontier={f'{n}({k})':lambda x,f=f,g=g:f(g(x)) for n,f in ops.items() for k,g in frontier.items()}; d.update(frontier)
 return d
worlds={'sin(sq(x))':lambda x:np.sin(x*x),'sq(sin(x))':lambda x:np.sin(x)**2,'cos(cube(x))':lambda x:np.cos(x**3),'x':lambda x:x,'outside':lambda x:np.exp(x)}
for name,truth in worlds.items():
 for depth in (1,2,3):
  lib=make(depth); keys=list(lib); A=np.array([f(x) for f in lib.values()]); B=np.array([f(z) for f in lib.values()]); errors=[]; hits=[]; rejects=[]
  for seed in range(100):
   rng=np.random.default_rng(seed); y=truth(x)+rng.normal(0,.03,len(x)); idx=rng.permutation(len(x)); tr,va=idx[:40],idx[40:]; score=((A[:,tr]-y[tr])**2).mean(1)+.0001*np.array([k.count('(') for k in keys]); k=score.argmin(); errors.append(np.mean((B[k]-truth(z))**2)); hits.append(keys[k]==name); rejects.append(np.mean((A[k,va]-y[va])**2)>.0025)
  print(name,depth,len(lib),f'MSE={np.mean(errors):.7f}',f'exact={np.mean(hits):.2%}',f'reject={np.mean(rejects):.2%}')
