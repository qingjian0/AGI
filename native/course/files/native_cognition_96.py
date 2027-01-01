import numpy as np
# Binary inference from sequential noisy evidence. Learn confidence stopping threshold on training episodes.
def data(seed,n,ps):
 r=np.random.default_rng(seed); y=r.choice([-1,1],n); p=r.choice(ps,n); z=np.where(r.random((n,32))<p[:,None],y[:,None],-y[:,None]); return y,z,p

def run(y,z,p,threshold,cal=.7):
 s=np.cumsum(z,axis=1)*np.log(cal/(1-cal)); hit=np.abs(s)>=threshold; k=np.where(hit.any(1),hit.argmax(1)+1,32); pred=np.where(s[np.arange(len(y)),k-1]>=0,1,-1); return np.mean(pred==y),k.mean(),np.mean((pred!=y)&(np.abs(s[np.arange(len(y)),k-1])>=np.log(19)))

def fixed(y,z,k): return np.mean(np.where(z[:,:k].sum(1)>=0,1,-1)==y),k
Y,Z,P=data(1,30000,[.6,.7,.9]); grid=np.arange(.5,8,.25); scores=[run(Y,Z,P,t) for t in grid]; t=grid[np.argmax([a-.005*k for a,k,_ in scores])]; print('learned threshold',t)
for name,ps in [('ID',[.6,.7,.9]),('hard OOD',[.51,.55,.6]),('easy OOD',[.85,.95]),('misleading OOD',[.35,.45])]:
 y,z,p=data(2,30000,ps); print(name)
 for k in [4,8,16,32]: print('fixed',k,fixed(y,z,k))
 print('adaptive',run(y,z,p,t)); print('95% stop',run(y,z,p,np.log(19)))
