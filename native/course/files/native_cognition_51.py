import numpy as np
# Known block routing (oracle), not learned routing.
D=32; V=32; N=128; threshold=.25
for mode in ['delta','protected','damped','blocks']:
 rows=[]
 for seed in range(10):
  rng=np.random.default_rng(seed); K=rng.normal(size=(N,D)); K/=np.linalg.norm(K,axis=1,keepdims=True); Y=rng.choice([-1.,1.],size=(N,V))
  blocks=[]; routes=[]; rejected=0
  for k,v in zip(K,Y):
   if not blocks: blocks.append([np.zeros((D,V)),np.empty((D,0))])
   M,Q=blocks[-1]; u=k-Q@(Q.T@k); u-=Q@(Q.T@u); s=u@u
   if mode=='blocks' and s<threshold:
    blocks.append([np.zeros((D,V)),np.empty((D,0))]); M,Q=blocks[-1]; u=k.copy(); s=u@u
   routes.append(len(blocks)-1)
   e=v-M.T@k
   if mode=='delta': M+=np.outer(k,e)
   elif mode=='protected' and s<1e-12: rejected+=1
   elif mode=='damped' and s<1e-12: rejected+=1
   else:
    M+=np.outer(u,e)/(s+(.01 if mode=='damped' else 0)); blocks[-1][1]=np.column_stack([Q,u/np.sqrt(s)])
  pred=np.array([blocks[b][0].T@k for b,k in zip(routes,K)])
  rows.append([np.mean((pred-Y)**2),sum(np.linalg.norm(m)**2 for m,q in blocks)**.5,len(blocks),rejected,sum(m.size+q.size for m,q in blocks)])
 print(mode, np.mean(rows,axis=0))
