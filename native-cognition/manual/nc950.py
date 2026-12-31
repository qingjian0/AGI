import numpy as np
from sklearn.ensemble import RandomForestRegressor
rng=np.random.default_rng(950)
def data(n,noise,mixed=False):
 x=rng.uniform(-1,1,(n,32)); z=rng.uniform(-1,1,(n,128)); c=rng.integers(0,4,n); a=rng.uniform(.4,1.5,n); b=rng.uniform(.4,1.5,n)*mixed
 def f(x): return a[:,None]*np.stack([np.ones_like(x),x,x*x,np.sin(5*x)],1)[np.arange(n),c]+b[:,None]*x*x
 y=f(x)+rng.normal(0,noise,x.shape); target=f(z)
 pred=[]; feat=[]
 for k in range(4):
  def basis(x): return [np.ones_like(x),x,x*x,np.sin(5*x)][k]
  u=basis(x); w=(u*y).sum(1)/((u*u).sum(1)+1e-9); pred.append(w[:,None]*basis(z)); feat.append(((y-w[:,None]*u)**2).mean(1))
 pred=np.stack([np.zeros_like(z)]+pred,1); loss=((pred-target[:,None])**2).mean(2)+np.array([0,.01,.01,.02,.03]); return np.stack([np.mean(y*y,1)]+feat,1),loss
X,Y=data(8000,.2); m=RandomForestRegressor(n_estimators=40,min_samples_leaf=10,n_jobs=2,random_state=950).fit(X,Y)
for noise in [.2,.5,1.]:
 for mixed in [False,True]:
  X,Y=data(3000,noise,mixed); i=np.arange(len(X)); choices=[np.zeros(len(X),int),np.full(len(X),Y.mean(0).argmin()),X.argmin(1),m.predict(X).argmin(1),Y.argmin(1)]; print(noise,mixed,*[round(Y[i,c].mean(),5) for c in choices])
