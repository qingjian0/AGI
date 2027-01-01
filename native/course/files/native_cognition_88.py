import numpy as np
# Learn shared oscillator dynamics from trajectories in unknown sheared coordinates.
# Each target gets n transitions; compare unrestricted polynomial regression and shared dynamics.
def sample(r,n,a,omega):
 x,z=r.normal(size=(2,n)); c,s=np.cos(omega),np.sin(omega); u=c*x-s*z; v=s*x+c*z
 return np.column_stack([x,z+a*x*x]),np.column_stack([u,v+a*u*u])
def phi(X):
 x,y=X.T; return np.column_stack([np.ones(len(x)),x,y,x*x,x*y,y*y,x**3,x*x*y,x*y*y,y**3,x**4,x**3*y,x*x*y*y,x*y**3,y**4])
def fit_shared(X,Y,w):
 x,y=X.T; u,v=Y.T;c,s=np.cos(w),np.sin(w)
 A=np.r_[s*x*x,u*u-c*x*x]; b=np.r_[u-c*x+s*y,v-s*x-c*y]; a=A@b/(A@A+1e-12)
 return a
def predict(X,a,w):
 x,y=X.T;z=y-a*x*x;c,s=np.cos(w),np.sin(w);u=c*x-s*z;return np.column_stack([u,s*x+c*z+a*u*u])
def run():
 r=np.random.default_rng(88); w=.4
 # infer common angle from first coordinate regression across source worlds
 estimates=[]
 for a in [-1.,-.4,.5,1.2]:
  X,Y=sample(r,256,a,w);x,y=X.T; coef=np.linalg.lstsq(np.column_stack([x,y,x*x]),Y[:,0],rcond=None)[0];estimates.append(np.arctan2(-coef[1],coef[0]))
 shared=np.mean(estimates); print('learned angle',shared)
 for target in [.4,.8]:
  for n in [4,8,32,128]:
   rows=[]
   for i in range(100):
    a=r.uniform(-2,2);X,Y=sample(r,n,a,target);Y+=r.normal(0,.03,Y.shape);T,U=sample(r,256,a,target)
    W=np.linalg.lstsq(phi(X),Y,rcond=None)[0];p=phi(T)@W
    b=fit_shared(X,Y,shared);q=predict(T,b,shared)
    # fit alternative angle using grid, choose by penalized training residual
    candidates=np.linspace(.1,1.1,101);errs=[];bs=[]
    for g in candidates:
     h=fit_shared(X,Y,g);bs.append(h);errs.append(np.mean((predict(X,h,g)-Y)**2))
    j=np.argmin(errs); use=errs[j]+.002<np.mean((predict(X,b,shared)-Y)**2)
    v=predict(T,bs[j],candidates[j]) if use else q
    rows.append([np.mean((p-U)**2),np.mean((q-U)**2),np.mean((v-U)**2),use])
   print(target,n,*np.round(np.mean(rows,axis=0),5))
if __name__=='__main__':run()
