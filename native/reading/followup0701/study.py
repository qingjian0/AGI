import sys
sigma=float(sys.argv[1]) if len(sys.argv)>1 else 0.0
prefix='noisy_' if sigma else ''
import csv,json
from pathlib import Path
import numpy as np
def load(n):
 return json.loads(Path(f'../../../native-cognition/evidence/native_cognition_{n}_{n+29}_results.json').read_text())
with open('history.csv','w') as f:
 out=csv.writer(f,lineterminator='\n')
 out.writerow(['batch','n','condition','model','mean_value'])
 for n in (691,721,751,781):
  groups={}
  for r in load(n):
   if n==721:
    i=np.argmin(r['validation'])
    assert i==r['selected'] and r['hard']==r['ood'][i]
    data={'hard':r['hard'],'soft':r['soft'],'best_single_test':min(r['ood']),'hit':int(i==np.argmin(r['ood']))}
   else:data={r.get('model',r.get('kind')):r.get('ood',r.get('mse'))}
   for name,v in data.items():
    key=(n,r.get('s',r.get('n',512)),r['task'] if n<=721 else str((r['scale'],r['novel'])),name)
    g=groups.setdefault(key,{})
    assert r['seed'] not in g
    g[r['seed']]=v
  for k,g in groups.items():
   assert set(g)=={0,1,2}
   out.writerow([*k,np.mean(list(g.values()))])
def basis(x,k):
 a,b=x.T
 z=np.c_[np.ones(len(a)),a,b,a*b,a*a,b*b,np.sin(a),np.cos(b)]
 return np.c_[z,np.sin(k*a)*b] if k else z
def fit(X,y):
 A=np.linalg.solve(X.T@X+.001*np.eye(X.shape[1]),X.T)
 w=A@y
 return w,np.mean(((y-X@w)/(1-(X*A.T).sum(1)))**2)
with open(prefix+'trials.csv','w') as f:
 out=csv.writer(f,lineterminator='\n')
 out.writerow(['seed','n','truth','choice','fixed','provided2','selected'])
 for seed in range(400):
  r=np.random.default_rng(701000+seed)
  x=r.normal(size=(32,2)); q=2*r.normal(size=(256,2))
  w=r.normal(size=8)*(r.random(8)<.35)
  noise=r.normal(size=32)
  def target(z,k):return basis(z,0)@w+np.sin(k*z[:,0])*z[:,1]
  for n in (8,16,32):
   for truth in (0,2,2.5):
    y=target(x[:n],truth)+sigma*noise[:n]
    fits=[fit(basis(x[:n],k),y) for k in range(5)]
    i=int(np.argmin([s for _,s in fits]))
    def loss(k):return np.mean((basis(q,k)@fits[k][0]-target(q,truth))**2)
    out.writerow([seed,n,truth,i,loss(0),loss(2),loss(i)])
a=np.loadtxt(prefix+'trials.csv',skiprows=1,delimiter=',')
with open(prefix+'summary.csv','w') as f:
 out=csv.writer(f,lineterminator='\n')
 out.writerow(['n','truth','fixed','provided2','selected','choose2','delta_low','delta_high'])
 for n in (8,16,32):
  for t in (0,2,2.5):
   b=a[(a[:,1]==n)&(a[:,2]==t)]
   d=b[:,6]-b[:,4]; h=1.96*d.std(ddof=1)/np.sqrt(len(d))
   out.writerow([n,t,*b[:,4:].mean(0),np.mean(b[:,3]==2),d.mean()-h,d.mean()+h])
