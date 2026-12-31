import numpy as np,csv
r=np.random.default_rng(956); d=24; rows=[]
def fit(x,y,b,l):
 z=x@b; return b@np.linalg.solve(z.T@z+l*np.eye(b.shape[1]),z.T@y)
for seed in range(5):
 q=np.linalg.qr(r.normal(size=(d,d)))[0]; bases=[]
 for j in range(2):
  W=q[:,3*j:3*j+3]@r.normal(size=(3,100)); est=[]
  for w in W.T:
   x=r.normal(size=(64,d)); est.append(fit(x,x@w+r.normal(0,.2,64),np.eye(d),.2))
  bases.append(np.linalg.svd(np.array(est).T,full_matrices=False)[0][:,:3])
 b=np.linalg.qr(np.column_stack(bases))[0]; I=np.eye(d)
 for n in [8,24,64]:
  for kind in ['known','mixed','unknown']:
   for t in range(100):
    w=(q[:,:3]@r.normal(size=3) if kind=='known' else q[:,:6]@r.normal(size=6)/np.sqrt(2) if kind=='mixed' else q[:,6:9]@r.normal(size=3)); x=r.normal(size=(n,d)); y=x@w+r.normal(0,.2,n)
    candidates=[(I,1.),(bases[0],.2),(bases[1],.2),(b,.2)]
    # soft prior via transformed basis
    P=b@b.T; candidates += [(P+(I-P)*s, .2) for s in [.1,.3,.6]]
    scores=np.zeros(len(candidates))
    for v in np.array_split(np.arange(n),4):
     tr=np.setdiff1d(np.arange(n),v)
     for i,(B,l) in enumerate(candidates): scores[i]+=np.sum((x[v]@fit(x[tr],y[tr],B,l)-y[v])**2)
    err=np.array([np.sum((fit(x,y,B,l)-w)**2) for B,l in candidates]); idx=[0,1+np.argmin(scores[1:3]),3,np.argmin(scores[:4]),np.argmin(scores)]
    rows.append([seed,n,kind,*err[idx]])
with open('/mnt/data/nc956_results.csv','w') as f:
 a=csv.writer(f);a.writerow(['seed','n','kind','independent','single','union','hard_select','soft_select']);a.writerows(rows)
for n in [8,24,64]:
 for k in ['known','mixed','unknown']:
  a=np.array([v[3:] for v in rows if v[1]==n and v[2]==k]);print(n,k,np.round(a.mean(0),5))
