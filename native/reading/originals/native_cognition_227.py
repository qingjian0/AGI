"""CPU NumPy. Independent seeds, paired models, held-out distribution shifts."""
import os,json
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
def sample(r,n,world):
    y=r.integers(2,size=n)
    def obs(rate):return y^(r.random(n)<rate)
    root=obs(.17)
    copies=np.stack([root]+[root^(r.random(n)<.02) for _ in range(6)],1)
    # Three sensors are conditionally independent given a hidden fault and truth.
    fault=r.random(n)<.19
    group=np.stack([obs(.08)^fault for _ in range(3)],1)
    good=obs(.21)
    biased=obs(np.where(y==1,.07,.39))
    X=np.c_[copies,group,good,biased]
    if world=='independent':
        X[:,:10]=np.stack([obs(p) for p in [.17]+[.1832]*6+[.2396]*3],1)
    if world=='moved':
        X=X[:,[7,8,10,11,9,5,6,0,1,2,3,4]]
    return X,y
def sigmoid(z):return 1/(1+np.exp(-np.clip(z,-35,35)))
def logistic(x,y):
    z=np.c_[np.ones(len(y)),x];w=np.zeros(z.shape[1])
    for _ in range(12):
        p=sigmoid(z@w)
        w-=np.linalg.solve((z.T*(p*(1-p)))@z+np.eye(len(w)),z.T@(p-y)+w)
    return w
def encode(x,ids):return x[:,ids]@(1<<np.arange(len(ids)))
def table(x,y,ids):
    idx=encode(x,ids)
    n=np.bincount(idx,minlength=2**len(ids))
    p=(np.bincount(idx,weights=y,minlength=len(n))+1)/(n+2)
    return np.average(-p*np.log2(p)-(1-p)*np.log2(1-p),weights=n),p
def fit(x,y):
    # Labeled calibration lets us distinguish agreement due to truth from shared errors.
    rates=np.array([(x[y==b].sum(0)+1)/(sum(y==b)+2) for b in (0,1)])
    residual=x-rates[y]
    corr=np.corrcoef(residual.T)
    top=sorted(range(12),key=lambda i:table(x,y,[i])[0])[:3]
    greedy=[]
    for _ in range(3):
        greedy.append(min((i for i in range(12) if i not in greedy),key=lambda i:table(x,y,greedy+[i])[0]))
    picks=[(ids,table(x,y,ids)[1]) for ids in (top,greedy)]
    w=logistic(x,y)
    def tree(xx,yy,ids):
        if len(ids)==3 or len(yy)<40:
            return (yy.sum()+1)/(len(yy)+2)
        i=min((i for i in range(12) if i not in ids),key=lambda i:table(xx,yy,[i])[0])
        return [i]+[tree(xx[xx[:,i]==b],yy[xx[:,i]==b],ids+[i]) for b in (0,1)]
    policy=tree(x,y,[])
    def read(u,node):
        if not isinstance(node,list):return node
        return np.where(u[:,node[0]]==0,read(u,node[1]),read(u,node[2]))
    def predict(u):
        ll=u@np.log(rates[1]/rates[0])+(1-u)@np.log((1-rates[1])/(1-rates[0]))
        return dict(adaptive3=read(u,policy),vote=u.mean(1),independent=sigmoid(ll),joint=sigmoid(w[0]+u@w[1:]),
                    **{name:p[encode(u,ids)] for name,(ids,p) in zip(['top3','greedy3'],picks)})
    return predict,dict(policy=policy,top=top,greedy=greedy,w=w.tolist(),corr=[corr[0,1],corr[7,8],corr[0,10]])
def evaluate(x,y,model):
    out={}
    bad=(x.sum(1)!=6)&((x.sum(1)>6)!=y)
    for name,p in model(x).items():
        ok=(p>=.5)==y
        high=np.maximum(p,1-p)>=.99
        out[name]=[ok.mean(),((p-y)**2).mean(),(high&~ok).mean(),high.mean(),ok[bad].mean()]
    return out
runs=[]
for seed in range(30):
    r=np.random.default_rng(22700+seed)
    model,row=fit(*sample(r,3000,'normal'))
    for world in ('normal','independent','moved'):
        x,y=sample(r,5000,world)
        row[world]=evaluate(x,y,model)
        if world=='moved':
            fresh,_=fit(*sample(r,300,world))
            row['refit']=evaluate(x,y,fresh)
    runs.append(row)
mean={w:{m:np.mean([a[w][m] for a in runs],0).tolist() for m in runs[0][w]} for w in ('normal','independent','moved','refit')}
for w,v in mean.items():
    print(w)
    for m,b in v.items():print(m,np.round(b,5))
print(np.mean([a['corr'] for a in runs],0),sum(len(set(i//7 for i in a['top']))==1 for a in runs),runs[0]['greedy'])
json.dump(dict(columns=['accuracy','brier','wrong_and_high','high','correct_when_strict_majority_wrong'],mean=mean,runs=runs),open('native_cognition_227_results.json','w'),indent=1)
