import numpy as np, itertools, csv
rng=np.random.default_rng(335)
x=((np.arange(256)[:,None]>>np.arange(8))&1).astype(np.int16)
f=np.column_stack([np.ones(256,dtype=np.int16),x,*[x[:,i]*x[:,j] for i,j in itertools.combinations(range(8),2)]])
h=[()]+[(i,) for i in range(37)]+list(itertools.combinations(range(37),2))
p=np.array([f[:,list(s)].sum(1)%2 for s in h],dtype=np.int16)
length=np.array([np.log2(3)+np.log2(sum(len(t)==len(s) for t in h)) for s in h])
rows=[]
for noise in [0,.1,.2,.3]:
 for n in [16,32,64,128]:
  vals=[]
  for trial in range(200):
   k=rng.integers(38,len(h)); idx=rng.choice(256,n,replace=False); test=np.setdiff1d(np.arange(256),idx); y=p[k,idx]^(rng.random(n)<noise); err=(p[:,idx]!=y).sum(1)
   hard=np.flatnonzero(err==0); a=hard[np.argmin(length[hard])] if len(hard) else 0
   b=np.argmin(err); c=np.argmin(length+err*np.log2((1-max(noise,.001))/max(noise,.001)))
   vals.append([len(hard)>0,*[(p[j,test]==p[k,test]).mean() for j in [a,b,c]],c==k])
  v=np.array(vals); m=v.mean(0); ci=1.96*(v[:,3]-v[:,1]).std(ddof=1)/np.sqrt(len(v)); rows.append([noise,n,*m,ci]); print(noise,n,np.round(m,4),round(ci,4))
with open('/mnt/data/native_cognition_335_results.csv','w') as out:
 w=csv.writer(out);w.writerow(['noise','samples','consistent_fraction','hard_accuracy','min_error_accuracy','mdl_accuracy','mdl_exact_recovery','paired_gain_ci_halfwidth']);w.writerows(rows)
