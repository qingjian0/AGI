import numpy as np
rng=np.random.default_rng(97)
N=30000; T=24
# Three sources; calibration labels are available on separate tasks.
print('N per environment',N,'observations per task',T,'calibration per source',40)
for name,p in [('normal',[.8,.7,.65]),('reversed',[.2,.7,.65]),('two reversed',[.2,.3,.65]),('shift after calibration',[.2,.3,.65])]:
 p=np.array(p); cal=np.array([.8,.7,.65]) if name=='shift after calibration' else p
 q=(rng.binomial(40,cal,size=(N,3))+1)/42
 y=rng.choice([-1,1],N); s=np.tile(np.arange(3),8)
 e=y[:,None]*np.where(rng.random((N,T))<p[s],1,-1)
 fixed=e@np.log(np.array([.8,.7,.65])/(1-np.array([.8,.7,.65])))[s]
 vote=e.sum(1)
 weighted=(e*np.log(q[:,s]/(1-q[:,s]))).sum(1)
 # Recompute accumulated evidence using reliability learned on calibration tasks.
 # Select source using calibration, with sign reversal if needed.
 best=np.argmax(abs(q-.5),axis=1); chosen=(e*(s[None,:]==best[:,None])).sum(1)*np.sign(q[np.arange(N),best]-.5)
 print(name)
 for label,z in [('fixed',fixed),('vote',vote),('calibrated',weighted),('single best',chosen)]:
  pred=np.where(z==0,1,np.sign(z)); print(label, f'acc={np.mean(pred==y)*100:.3f}% high_wrong={np.mean((pred!=y)&(abs(z)>np.log(19)))*100:.3f}%' if label in ('fixed','calibrated') else f'acc={np.mean(pred==y)*100:.3f}%')
