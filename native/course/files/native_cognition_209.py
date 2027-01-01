"""Python + numpy. Jointly learn two retention rates and two query gates."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,json
def sigmoid(z):return 1/(1+np.exp(-np.clip(z,-60,60)))
def train(seed,mode):
    r=np.random.default_rng(seed+20900)
    d=r.uniform(.25,.75,2)
    z=r.normal(0,.1,2)
    if mode!='soft':z=sigmoid(z)
    initial=d.tolist()
    def gate():return sigmoid(z) if mode=='soft' else z.copy()
    k=np.arange(8,-1,-1)[:,None]
    m=np.zeros(4);v=m.copy()
    for t in range(1,801):
        x=r.choice([-1.,1.],(192,9))
        y=np.c_[x.sum(1)>0,x[:,-1]>0]
        h=x@d**k
        dh=x@(k*d**np.maximum(k-1,0))
        p=gate()
        W=np.vstack([p,1-p])
        e=4*(sigmoid(4*h@W)-y)/len(x)
        grad=np.r_[((e@W.T)*dh).sum(0), (h[:,0]-h[:,1])@e*(p*(1-p) if mode=='soft' else 1)]
        if mode=='penalty' and t>400:grad[2:]+=.01*(1-2*p)
        m=.9*m+.1*grad;v=.999*v+.001*grad**2
        step=.025*m/(1-.9**t)/(np.sqrt(v/(1-.999**t))+1e-8)
        d=np.clip(d-step[:2],0,1)
        z-=step[2:]
        if mode!='soft':z=np.clip(z,0,1)
    return initial,d,np.vstack([gate(),1-gate()])
def run(seed):
    models={s:train(seed,s) for s in ['soft','project','penalty']}
    out={s:dict(initial=i,d=d.tolist(),W=w.tolist(),scores={}) for s,(i,d,w) in models.items()}
    r=np.random.default_rng(2080+seed)
    for n in [9,129,1024,10000,100000]:
        x=r.integers(0,2,(576,n),dtype=np.int8)*2-1
        x=x[x.sum(1)!=0][:512]
        a=np.ones(n,dtype=np.int8);a[n//2+1:]=-1
        x=np.vstack([x,a,a[::-1],-a,-a[::-1]])
        y=np.c_[x.sum(1)>0,x[:,-1]>0]
        conflict=y[:512,0]!=y[:512,1]
        for s,(_,d,w) in models.items():
            basis=d**np.arange(n-1,-1,-1)[:,None]
            h=np.vstack([b.astype(float)@basis for b in np.split(x,12)])
            def ok(scale):return ((h*scale@w>0)==y).all(1)
            base=ok(1)
            robust=base&ok([1000,1])&ok([1,1000])
            out[s]['scores'][n]=[base[:512].mean(),base[:512][conflict].mean(),robust[:512].mean(),base[512:].mean()]
    return out
raw=[run(i) for i in range(10)]
mean={s:{n:np.mean([b[s]['scores'][n] for b in raw],0).tolist() for n in raw[0][s]['scores']} for s in raw[0]}
print(mean)
for b in raw: print(b['penalty']['d'],b['penalty']['W'])
print(raw[0]['soft']['W'])
json.dump(dict(columns=['joint','joint_on_conflicts','joint_all_scales','joint_blocked'],mean=mean,seeds_0_to_9=raw),open('native_cognition_209_results.json','w'),indent=2)
