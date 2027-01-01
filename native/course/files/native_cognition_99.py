import numpy as np
rng=np.random.default_rng(99)
N=4000; T=240; B=20
# Three sources, two recurring regimes and one novel regime.
A=np.array([.85,.75,.65]); Bp=1-A; C=np.array([.85,.25,.65])
for name, regimes, rate in [('return',[A,Bp,A],.25),('novel',[A,Bp,C],.25),('no_feedback',[A,Bp,A],0.)]:
 p=np.repeat(np.array(regimes),80,axis=0)
 y=rng.choice([-1,1],(N,T)); e=y[:,:,None]*np.where(rng.random((N,T,3))<p,1,-1); audit=rng.random((N,T))<rate
 # shared initial calibration, not oracle parameters
 init=(rng.binomial(40,A,(N,3))+1)/42
 for method in ['fast','slow','archive']:
  r=init.copy(); mem=np.stack([init,np.full_like(init,.5),np.full_like(init,.5)],axis=1); counts=np.ones((N,3))*8; used=np.ones(N,dtype=int); active=np.zeros(N,dtype=int); hist=np.zeros((N,8,3)); n=np.zeros(N,dtype=int); correct=np.zeros((N,T),bool)
  for t in range(T):
   w=np.log(np.clip(r,.02,.98)/np.clip(1-r,.02,.98)); correct[:,t]=(np.where((w*e[:,t]).sum(1)>=0,1,-1)==y[:,t]); idx=np.flatnonzero(audit[:,t]); v=(e[idx,t]==y[idx,t,None]).astype(float)
   if method!='archive': r[idx]+=(.25 if method=='fast' else .04)*(v-r[idx]); continue
   hist[idx,n[idx]%8]=v; n[idx]+=1
   # evaluate recent feedback against saved states; allocate if all distant
   for j in idx:
    a=active[j]; m=min(n[j],8); obs=hist[j,:m].mean(0)
    if m>=8:
     dist=((mem[j,:used[j]]-obs)**2).mean(1); best=int(dist.argmin())
     if dist[a]>.075 and dist[best]+.035<dist[a]: a=best
     elif dist.min()>.10 and used[j]<3:
      a=used[j]; used[j]+=1; mem[j,a]=obs; counts[j,a]=8
    active[j]=a; counts[j,a]+=1; mem[j,a]+=(v[np.searchsorted(idx,j)]-mem[j,a])*max(.035,1/counts[j,a]); r[j]=mem[j,a]
  print(name,method,'overall %.3f first20_return %.3f last40 %.3f'%(100*correct.mean(),100*correct[:,160:180].mean(),100*correct[:,200:].mean()),'slots %.2f'%used.mean())
