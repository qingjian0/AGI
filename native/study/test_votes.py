import numpy as np,csv
import zipfile,io
z=zipfile.ZipFile("../archive/NC979.zip")
d=np.loadtxt(io.BytesIO(z.read('NC979/guard.csv')),delimiter=',',skiprows=1)
d=d[(d[:,1]==.15)&(d[:,2]==10)&(d[:,7]==1)]
T=d[:,-3:]
M=np.load(io.BytesIO(z.read('NC979/memory.npy')))
assert np.array_equal(T,M)
rows=[]
for i,row in enumerate(d):
 seed=int(row[0]); r=np.random.default_rng(1097700+seed)
 r.random(2);r.random((80,2));r.normal(size=80);r.normal(size=(80,3))
 u=r.uniform(-1,1,(288,2));w=np.r_[r.normal(size=2),r.uniform(-.25,.25)]
 assert np.isclose(np.mean((np.tanh(u[32:]@M[i,:2]+M[i,2])-np.sign(u[32:]@w[:2]+w[2]))**2),row[5])
 r=np.random.default_rng(2079000+seed)
 X=np.c_[r.uniform(-1,1,(272,2)),np.ones(272)]
 a,b=X[:,:2].T
 y=np.c_[np.sign(X@w),np.sign(X@w+.2*np.linalg.norm(w[:2])),np.sign(X@r.normal(size=3)),np.sin(5*a),a*b]
 P=np.tanh(X@M.T)
 for noise in [.15,.45]:
  o=y[:16]+r.normal(0,noise,(16,5))
  def fit(idx,exclude=False):
   A=X[idx]; Y=o[idx]
   score=((P[idx,:,None]-Y[:,None,:])**2).mean(0)
   if exclude: score[i]=np.inf
   ids=score.argmin(0)
   V=np.c_[np.linalg.solve(A.T@A+.2*np.eye(3),A.T@Y),M[ids].T]
   for _ in range(100):
    h=np.tanh(A@V)
    V-=.6*(A.T@((h-np.tile(Y,2))*(1-h*h))/len(A)+.001*V)
   return np.stack(np.split(np.tanh(X@V),2,axis=1)),ids
  allids=np.arange(16)
  pred,ids=fit(allids)
  loo,_=fit(allids,True)
  cv=np.zeros((2,5)); votes=np.zeros(5)
  for v in np.array_split(allids,4):
   f,_=fit(np.setdiff1d(allids,v))
   cv+=((f[:,v]-o[v])**2).mean(1)/4
   e=((f[:,v]-o[v])**2).mean(1); votes+=e[1]<e[0]
  use=(cv[1]+.005<cv[0])
  safe=use&(votes>=3)
  def loss(z): return ((z[16:]-y[16:])**2).mean(0)
  F,W=map(loss,pred)
  for t in range(5):
   rows.append([seed,noise,t,ids[t],int(use[t]),F[t],W[t],np.where(use,W,F)[t],np.where(safe,W,F)[t],int(safe[t])])
with open('results.csv','w') as fp:
 out=csv.writer(fp);out.writerow('seed noise task id use fresh warm gated consensus accepted'.split());out.writerows(rows)
for s in [.15,.45]:
 for t in range(5):
  v=np.array([a[4:] for a in rows if a[1]==s and a[2]==t])
  diff=v[:,1]-v[:,3]
  print(s,t,v.mean(0).round(5),np.round(diff.mean()+np.array([-1,1])*1.973*diff.std(ddof=1)/np.sqrt(len(v)),5))
