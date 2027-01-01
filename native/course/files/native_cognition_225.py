"""CPU NumPy. 128 keys, 16 known + 16 novel queries per independent bank.
Train/calibration/test banks disjoint. Strict identity, no accidental payload hits."""
import os,json
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
W=np.array(json.load(open('native_cognition_224_results.json'))['weights']).mean(0).clip(0)**.5
def sample(seed,noise=.6,rho=0):
    rng=np.random.default_rng(seed)
    def unit(z):
        z=z*W
        return z/np.linalg.norm(z,axis=-1,keepdims=True)
    def view(z):
        return np.concatenate([(z+noise*rng.normal(size=z.shape))/np.sqrt(1+noise**2),rng.normal(size=(*z.shape[:2],32))],-1)
    ids=rng.normal(size=(256,128,16))
    keys=unit(view(ids))
    novel=rho*ids[:,16:32]+np.sqrt(1-rho**2)*rng.normal(size=(256,16,16))
    queries=np.concatenate([ids[:,:16],novel],1)
    total=0;rows=[];hits=[]
    for i in range(4):
        total=total+view(queries)
        sims=unit(total)@keys.transpose(0,2,1)
        second,first=np.partition(sims,-2,axis=2)[:,:,-2:].transpose(2,0,1)
        rows.append(np.stack([first,first-second],-1).reshape(-1,2))
        hits.append((sims.argmax(2)==np.arange(32)) & (np.arange(32)<16))
    return np.array(rows),np.array(hits).reshape(4,-1)
known=np.tile(np.arange(32)<16,256)
def sigmoid(x):return 1/(1+np.exp(-np.clip(x,-40,40)))
def fit(X,Y):
    params=[]
    for x,y in zip(X,Y):
        z=np.c_[np.ones(len(x)),x];w=np.zeros(3)
        for _ in range(15):
            p=sigmoid(z@w)
            w-=np.linalg.solve((z.T*(p*(1-p)))@z+.01*np.eye(3),z.T@(p-y)+.01*w)
        params.append(w)
    return np.array(params)
def scores(X):
    p=sigmoid((X*B[:,None,1:]).sum(2)+B[:,0,None])
    return dict(sim=X[0,:,0],gap=X[0,:,1],logit=p[0],four=p[3],adaptive=p.max(0))
B=fit(*sample(22501))
cal=scores(sample(22502)[0])
cuts={k:float(np.quantile(v[~known],.95,method='higher')) for k,v in cal.items()}
def test(seed,noise,rho):
    X,Y=sample(seed,noise,rho);S=scores(X)
    p=sigmoid((X*B[:,None,1:]).sum(2)+B[:,0,None])
    out={}
    for k in ['forced',*S]:
        accept=np.ones(len(known),bool) if k=='forced' else S[k]>cuts[k]
        steps=np.full(len(known),4 if k=='four' else 1)
        if k=='adaptive':
            steps=np.where(accept,(p>cuts[k]).argmax(0)+1,4)
        correct=Y[steps-1,np.arange(len(known))]&accept
        out[k]=[accept[~known].mean(),accept.mean(),correct[known].mean(),correct.sum()/max(1,accept.sum()),steps.mean()]
    return out
data={}
for name,noise,rho in [('standard',.6,0),('similar',.6,.85),('noisy',1.2,0)]:
    a=[test(i,noise,rho) for i in range(22503,22507)]
    avg={k:np.mean([s[k] for s in a],0).tolist() for k in a[0]}
    data[name]=dict(mean=avg,runs=a)
    for k,v in avg.items():print(name,k,np.round(v,4))
json.dump(dict(columns=['novel_false_accept','coverage','known_correct','precision','observations'],thresholds=cuts,logistic=B.tolist(),results=data),open('native_cognition_225_results.json','w'),indent=2)
hard=scores(sample(22507,.6,.85)[0])
strict={k:float(np.quantile(v[~known],.95,method='higher')) for k,v in hard.items()}
cuts=strict
a=[test(i,.6,.85) for i in range(22508,22512)]
avg={k:np.mean([s[k] for s in a],0).tolist() for k in a[0]}
for k,v in avg.items():print('strict',k,np.round(v,4))
path='native_cognition_225_results.json'
with open(path) as f:report=json.load(f)
report['strict_thresholds']=strict
report['results']['similar_recalibrated']=dict(mean=avg,runs=a)
with open(path,'w') as f:json.dump(report,f,indent=2)
