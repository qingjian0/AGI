import numpy as np,csv
def target(x):
 a,b,c=x.T
 return np.array([a*b*c,np.sin(2*a)+np.cos(b),a*b+np.sin(2*c),a*np.sin(2*b),a/(1+b*b)]).T
def design(x):
 a,b,c=x.T
 base=np.c_[np.ones(len(a)),x]
 p=np.c_[base,a*b,a*c,b*c,a*b*c,a*a,b*b,c*c]
 trig=np.c_[base,np.sin(2*x),np.cos(x)]
 return [p,trig,np.c_[p,trig[:,4:],a*np.sin(2*b)]]
def draw(r,n,s,noise):
 x=r.normal(size=(n,3))*s
 return design(x),target(x)+noise*r.normal(size=(n,5))
with open('paired.csv','w') as f:
 out=csv.writer(f,lineterminator='\n')
 out.writerow(['seed','task','id_pick','wide_pick','id_mse','wide_mse','best_test_mse','id_near','wide_near'])
 for seed in range(600):
  r=np.random.default_rng(601000+seed)
  X,y=draw(r,48,1,.2)
  W=[np.linalg.lstsq(x,y,rcond=None)[0] for x in X]
  def errors(n,s,noise):
   z,t=draw(r,n,s,noise)
   return np.array([np.mean((x@w-t)**2,axis=0) for x,w in zip(z,W)])
  i=errors(16,1,.2).argmin(0)
  j=errors(16,2,.2).argmin(0)
  e=errors(512,2,0)
  near=errors(512,1,0)
  for k in range(5):out.writerow([seed,k,i[k],j[k],e[i[k],k],e[j[k],k],e[:,k].min(),near[i[k],k],near[j[k],k]])
a=np.loadtxt('paired.csv',skiprows=1,delimiter=',').reshape(600,5,9)
with open('summary.csv','w') as f:
 out=csv.writer(f,lineterminator='\n')
 out.writerow(['test_scale','task','id','wide','delta','low95','high95'])
 for k,b in enumerate(a.transpose(1,0,2)):
  for scale,col in [(2,4),(1,7)]:
   d=b[:,col+1]-b[:,col]
   h=1.96*d.std(ddof=1)/np.sqrt(len(d))
   out.writerow([scale,k,*b[:,col:col+2].mean(0),d.mean(),d.mean()-h,d.mean()+h])
