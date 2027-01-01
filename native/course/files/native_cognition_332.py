import numpy as np,csv,itertools
rng=np.random.default_rng(332)
d=8
pairs=list(itertools.combinations(range(d),2))
def features(x,k):
 a=[np.ones(len(x),dtype=np.uint8),*x.T]
 if k==2:a.extend(x[:,i]*x[:,j] for i,j in pairs)
 return np.stack(a,1)
def solve(x,y):
 a=np.column_stack((x,y)).copy();r=0;p=[]
 for j in range(x.shape[1]):
  ix=np.flatnonzero(a[r:,j])
  if not len(ix):continue
  i=r+ix[0];a[[r,i]]=a[[i,r]];mask=a[:,j].astype(bool);mask[r]=False;a[mask]^=a[r];p.append(j);r+=1
  if r==len(a):break
 if np.any(a[r:,-1]):return None
 w=np.zeros(x.shape[1],dtype=np.uint8);w[p]=a[:r,-1];return w
rows=[]
for family in (1,2):
 for n in (12,24,40,64):
  scores=[]
  for _ in range(200):
   x=rng.integers(0,2,(n, d),dtype=np.uint8);t=rng.integers(0,2,(256,d),dtype=np.uint8)
   w=rng.integers(0,2,features(x,family).shape[1],dtype=np.uint8)
   if family==2:w[-1]=1
   y=features(x,family)@w%2;truth=features(t,family)@w%2
   candidates=[solve(features(x,k),y) for k in (1,2)]
   k=1 if candidates[0] is not None else 2;v=candidates[k-1]
   scores.append([np.mean(features(t,k)@v%2==truth),k==family,np.mean(features(t,2)@candidates[1]%2==truth)])
  a=np.array(scores);rows.append([family,n,*a.mean(0),1.96*a[:,0].std(ddof=1)/np.sqrt(len(a))])
with open('/mnt/data/native_cognition_332_results.csv','w') as f:
 c=csv.writer(f);c.writerow(['degree','samples','selected_accuracy','family_accuracy','quadratic_baseline','accuracy_ci95_halfwidth']);c.writerows(rows)
for r in rows:print(r)
