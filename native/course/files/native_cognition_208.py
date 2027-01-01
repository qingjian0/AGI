"""CPU, Python 3 + NumPy. Exponential sums evaluated in float64."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,json
modes=['sigmoid','clip','fixed','binary','multi','routed']
weights={}
def gate(a,mode):
    p=1/(1+np.exp(-a))
    if mode=='clip':return np.clip(.5+.25*a,0,1),.25*((abs(a)<2))
    if mode in ('fixed','routed'):return np.array([0.,1.]),np.zeros(2)
    return ((p>.5).astype(float) if mode=='binary' else p),p*(1-p)
def train(seed,mode):
    r=np.random.default_rng(seed)
    a=np.linspace(-1,1,4 if mode=='multi' else 2)
    W=np.random.default_rng(2070+seed).normal(0,.1,(len(a),2))
    mask=np.array([[0,1],[1,0]]) if mode=='routed' else np.ones_like(W)
    W*=mask
    m=[0,0];v=[0,0];powers=np.arange(8,-1,-1)[:,None]
    for t in range(1,801):
        x=r.choice([-1.,1.],(192,9))
        d,g=gate(a,mode)
        h=x@(d**powers)
        dh=x@(np.maximum(powers,0)*d**np.maximum(powers-1,0)*g)
        e=(1/(1+np.exp(-np.clip(h@W,-50,50)))-np.c_[x.sum(1)>0,x[:,-1]>0])/len(x)
        for j,(p,grad) in enumerate([(W,(h.T@e)*mask),(a,((e@W.T)*dh).sum(0))]):
            m[j]=.9*m[j]+.1*grad;v[j]=.999*v[j]+.001*grad**2
            p-=.04*m[j]/(1-.9**t)/(np.sqrt(v[j]/(1-.999**t))+1e-8)
    return gate(a,mode)[0],W
def run(seed):
    models={k:train(seed,k) for k in modes}
    d,w=models["clip"];keep=np.abs(w).argmax(0)
    models["pruned"]=(d,w*(np.arange(2)[:,None]==keep))
    r=np.random.default_rng(2080+seed)
    out={}
    for name,(d,w) in models.items():
        weights[f'{name}_{seed}_d']=d;weights[f'{name}_{seed}_W']=w
        out[name+'_d']=d.tolist()
    for n in [9,129,1024,10000,100000]:
        x=r.integers(0,2,(576,n),dtype=np.int8)*2-1
        x=x[x.sum(1)!=0][:512]
        assert len(x)==512
        a=np.ones(n,dtype=np.int8);a[n//2+1:]=-1
        x=np.vstack([x,a,a[::-1],-a,-a[::-1]])
        truth=np.c_[x.sum(1)>0,x[:,-1]>0]
        ds=np.concatenate([t[0] for t in models.values()])
        basis=ds**np.arange(n-1,-1,-1)[:,None]
        states=np.vstack([part.astype(float)@basis for part in np.split(x,12)])
        i=0
        for name,(d,w) in models.items():
            h=states[:,i:i+len(d)];i+=len(d)
            ok=(h@w>0)==truth
            out[name+'_'+str(n)]=[ok[:512,0].mean(),ok[:512,1].mean(),ok[:512].all(1).mean(),ok[512:].all(1).mean(),((h[:512,d.argmax()]>0)==truth[:512,0]).mean()]
    return out
raw=[run(i) for i in range(5)]
mean={k:np.mean([d[k] for d in raw],0).tolist() for k in raw[0]}
for m in modes+["pruned"]:print(m,mean[m+'_d'],[round(mean[m+'_'+str(n)][2],5) for n in [9,129,1024,10000,100000]],mean[m+'_100000'],mean[m+'_129'][3])
s=np.ones(100000);s[50001:]=-1
numeric={str(t.__name__):[float(np.cumsum(x,dtype=t)[-1]) for x in [s,s[::-1],np.ones(100000)]] for t in [np.float16,np.float32,np.float64,np.int32]}
print(numeric)
with open('native_cognition_208_results.json','w') as f:json.dump(dict(columns=['majority','latest','joint','blocked_joint','slow_sign_majority'],precision_cases=['positive_first','negative_first','all_positive'],precision=numeric,mean=mean,raw=raw),f,indent=2)
np.savez_compressed('native_cognition_208_weights.npz',**weights)
