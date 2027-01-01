import numpy as np
N,T=4000,240
rng=np.random.default_rng(98)
methods=['static','cumulative','fast','slow','adaptive']
for world in ['stable','abrupt','gradual','return']:
 p=np.tile([.85,.75,.65],(T,1))
 if world=='abrupt': p[80:]=1-p[80:]
 if world=='gradual': p[60:160]=np.linspace(p[0],1-p[0],100);p[160:]=1-p[160:]
 if world=='return': p[80:160]=1-p[80:160]
 y=rng.choice([-1,1],(T,N)); ok=rng.random((T,N,3))<p[:,None,:]; e=y[:,:,None]*np.where(ok,1,-1)
 audit=rng.random((T,N))<.25
 print(world,'audit',audit.sum())
 for m in methods:
  r=np.broadcast_to(p[0],(N,3)).copy(); count=np.full((N,1),40.); fast=r.copy(); slow=r.copy(); hits=[]; errs=[]
  for t in range(T):
   w=np.log(np.clip(r,.02,.98)/np.clip(1-r,.02,.98)); z=(w*e[t]).sum(1); pred=np.where(z>=0,1,-1); hits.append(np.mean(pred==y[t])); errs.append(np.mean((pred!=y[t])&(abs(z)>np.log(19))))
   a=audit[t,:,None]; v=ok[t].astype(float)
   if m=='cumulative': count+=a;r+=a*(v-r)/count
   if m in ('fast','slow'): r+=a*(.25 if m=='fast' else .04)*(v-r)
   if m=='adaptive':
    fast+=a*.25*(v-fast);slow+=a*.04*(v-slow)
    gate=np.max(abs(fast-slow),axis=1,keepdims=True)>.22
    r=np.where(gate,fast,slow)
  h=np.array(hits); print(f'{m:10s} overall={100*h.mean():.2f} early={100*h[80:100].mean():.2f} late={100*h[140:160].mean():.2f} return={100*h[160:180].mean():.2f} confident_wrong={100*np.mean(errs):.2f}')
