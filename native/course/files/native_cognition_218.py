"""NumPy CPU. Online block predictions. Baseline x+2 subtracted."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,json,itertools
grid=[('h',t) for t in np.arange(6.5,9.51,.25)]+[('w',t) for t in np.arange(.8,3.01,.05)]
def features(x):
    return np.array([[np.maximum(x-t,0),0*x] if k=='h' else [np.sin(t*x),np.cos(t*x)] for k,t in grid])
def fit(x,y):
    A=features(x)
    c=np.einsum('n,gnk->gk',y,np.linalg.pinv(A))
    loss=((np.einsum('gk,gkn->gn',c,A)-y)**2).sum(1)
    score=loss+np.array([2 if k=='h' else 3 for k,t in grid])*np.log(len(x))
    i=score.argmin()
    return [(int(i),c[i])] if score[i]<y@y else []
def pred(A,m):
    return sum((c@A[i] for i,c in m),np.zeros(A.shape[-1]))
from functools import lru_cache
def run(seed):
    r=np.random.default_rng(seed)
    t=r.uniform(7,8.5);w=r.uniform(1,2.8);p=r.uniform(0,6.28)
    lengths=r.integers(35,56,6)
    stage=np.repeat(np.arange(6),lengths)
    a,b=np.array([(0,0),(1,0),(0,1),(1,1),(0,0),(1,-1)])[stage].T
    x=r.uniform(1,11,len(stage))
    clean=a*2*np.maximum(x-t,0)+b*1.25*np.sin(w*x+p)
    y=clean+r.normal(size=len(x))
    A=features(x)
    @lru_cache(None)
    def learn(lo,end):
        return fit(x[lo:end],y[lo:end])
    def stream(mode):
        bank={};m=[];start=0;alarms=[];forecast=np.zeros(len(x))
        for j in range(0,len(x),4):
            end=min(j+4,len(x))
            forecast[j:end]=pred(A[:,:,j:end],m)
            if end<8:continue
            if mode!='no_reset' and end-start>=20:
                err=y[end-8:end]-pred(A[:,:,end-8:end],m)
                if err@err>22:
                    start=end-8;alarms.append(end)
            lo=max(start,end-40)
            fresh=learn(lo,end)
            opts=[[],fresh]
            for signs in itertools.product([0,1,-1],repeat=len(bank)):
                if mode=='no_mix' and sum(map(abs,signs))>1:continue
                opts.append([(i,s*c) for (i,c),s in zip(bank.values(),signs) if s])
            def cost(model):
                e=y[lo:end]-pred(A[:,:,lo:end],model)
                return e@e+2*len(model)
            m=min(opts,key=cost)
            if mode!='no_bank' and end-lo>=24 and fresh and cost([])-cost(fresh)>16:
                i,c=fresh[0]
                bank.setdefault(grid[i][0],(i,c))
        return forecast,alarms
    result={}
    borders=lengths.cumsum()[:-1]
    for mode in ['full','no_bank','no_reset','no_mix']:
        forecasts,alarms=stream(mode)
        e=(forecasts-clean)**2
        hits=sum(any(j<z<=j+12 for z in alarms) for j in borders)
        result[mode]=[float(np.sqrt(e.mean())),*[float(np.sqrt(e[stage==s].mean())) for s in range(6)],int(hits),len(alarms)]
    return result
runs=[run(i+21800) for i in range(120)]
mean={k:np.mean([o[k] for o in runs],axis=0).tolist() for k in runs[0]}
for k,v in mean.items():print(k,np.round(v,4))
json.dump(dict(columns=['rmse','base','hinge','wave','sum','return','difference','hits12','alarms'],mean=mean,runs=runs),open('native_cognition_218_results.json','w'))
