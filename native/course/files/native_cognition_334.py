import numpy as np, itertools, csv
rng=np.random.default_rng(334)
d=8
X=np.array(list(itertools.product(range(2),repeat=d)),dtype=np.uint8)
F=np.column_stack([np.ones(len(X),dtype=np.uint8),X]+[X[:,i]*X[:,j] for i in range(d) for j in range(i+1,d)])
p=F.shape[1]
S=np.zeros((1+p+p*(p-1)//2,p),dtype=np.uint8)
k=1
for n in (1,2):
 for ids in itertools.combinations(range(p),n):
  S[k,list(ids)]=1;k+=1
pred=(S@F.T)%2

def solve(A,b):
 a=np.column_stack([A,b]).copy();r=0; piv=[]
 for j in range(p):
  ix=np.flatnonzero(a[r:,j])
  if not len(ix):continue
  i=r+ix[0];a[[r,i]]=a[[i,r]];mask=a[:,j].astype(bool);mask[r]=False;a[mask]^=a[r];piv.append(j);r+=1
  if r==len(a):break
 w=np.zeros(p,dtype=np.uint8);w[piv]=a[:r,-1];return w
rows=[]
for sparsity in (2,6):
 for n in (8,16,24,37,48):
  scores=[];hits=[]
  for t in range(100):
   w=np.zeros(p,dtype=np.uint8);w[rng.choice(p,sparsity,replace=False)]=1;y=F@w%2
   ix=rng.choice(len(X),n,replace=False);test=np.setdiff1d(np.arange(len(X)),ix)
   base=solve(F[ix],y[ix]);match=np.flatnonzero(np.all(pred[:,ix]==y[ix],axis=1));candidate=S[match[0]] if len(match) else base
   scores.append([np.mean((F[test]@v%2)==y[test]) for v in (base,candidate)]);hits.append([np.array_equal(v,w) for v in (base,candidate)])
  a=np.array(scores);h=np.mean(hits,axis=0);delta=a[:,1]-a[:,0];row=[sparsity,n,*a.mean(0),*h,delta.mean(),1.96*delta.std(ddof=1)/10];rows.append(row);print(row)
with open('/mnt/data/native_cognition_334_results.csv','w') as f:
 w=csv.writer(f);w.writerow(['true_terms','samples','gf2_accuracy','sparse_accuracy','gf2_recovery','sparse_recovery','paired_gain','ci95_halfwidth']);w.writerows(rows)
