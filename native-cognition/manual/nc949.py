import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier
# Four synthetic failure causes: noise, parameter shift, structural shift, temporal shift.
def data(seed,n,sigma):
 r=np.random.default_rng(seed); x=r.uniform(-1,1,(n,32)); t=np.arange(32)>=16; c=r.integers(0,4,n); a=r.uniform(.5,1.5,(n,1)); e=r.normal(0,sigma,(n,32)); e+=np.select([(c==0)[:,None],(c==1)[:,None],(c==2)[:,None],(c==3)[:,None]],[r.normal(0,.6,(n,32)),a*x,a*(x*x-1/3),a*x*t]);
 def corr(z): return np.mean(e*z,axis=1)
 return np.column_stack([np.mean(e**2,axis=1),corr(x),corr(x*x-1/3),corr(x*t)-corr(x*(~t))]),c
X,y=data(1,12000,.2)
models=[LogisticRegression(max_iter=500).fit(X[:,:1],y),LogisticRegression(max_iter=500).fit(X,y),RandomForestClassifier(n_estimators=60,max_depth=9,random_state=1,n_jobs=2).fit(X,y)]
for s in [.2,.4,.8]:
 X,y=data(2,10000,s); print(s,*[round(accuracy_score(y,m.predict(X[:,:1] if i==0 else X)),4) for i,m in enumerate(models)])
