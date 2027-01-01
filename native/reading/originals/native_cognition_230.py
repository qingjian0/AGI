"""NumPy CPU. Six possible parents, one outcome. Predictions are mean responses."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,json,itertools
n=6
test=[]
for i,j in itertools.combinations(range(n),2):
    for a,b in itertools.product([-1.5,1.5],repeat=2):
        x=np.zeros(n);x[i]=a;x[j]=b;test.append(x)
test=np.array(test)
def neural(x,y,seed):
    r=np.random.default_rng(seed)
    P=[r.normal(0,.55,(6,24)),r.normal(0,.5,24),r.normal(0,.15,24),np.zeros(6),np.zeros(1)]
    m=[0]*5;v=[0]*5
    for t in range(1,501):
        ind=r.integers(len(x),size=96)
        u=x[ind];W,b,V,L,c=P
        h=np.tanh(u@W+b)
        e=(h@V+u@L+c-y[ind])/len(ind)
        d=e[:,None]*V*(1-h*h)
        for j,g in enumerate([u.T@d,d.sum(0),h.T@e,u.T@e,e.sum(keepdims=True)]):
            g=g+.001*P[j]
            m[j]=.9*m[j]+.1*g;v[j]=.999*v[j]+.001*g*g
            P[j]-=(.012 if t<400 else .003)*m[j]/(1-.9**t)/(np.sqrt(v[j]/(1-.999**t))+1e-8)
    return np.tanh(test@W+b)@V+test@L+c,P
def poly(x):
    return np.column_stack([np.ones(len(x)),x]+[x[:,i]*x[:,j] for i,j in itertools.combinations(range(n),2)])
def select(X,y):
    # Screen with training rows, select shape or reject using a separate split.
    u=X[:,1:];cut=768;Z=poly(u)
    pairs=list(itertools.combinations(range(n),2))
    i,j=pairs[abs(np.linalg.lstsq(Z[:cut],y[:cut],rcond=None)[0][7:]).argmax()]
    scores=[]
    for beta in [0,.25,.5,1,2,4]:
        D=np.c_[X,np.tanh(beta*u[:,i]*u[:,j])]
        err=D[cut:]@np.linalg.lstsq(D[:cut],y[:cut],rcond=None)[0]-y[cut:]
        scores.append((np.mean(err**2)+.025*(beta>0),beta))
    beta=min(scores)[1]
    def design(x):return np.c_[np.ones(len(x)),x,np.tanh(beta*x[:,i]*x[:,j])]
    return design(test)@np.linalg.lstsq(design(u),y,rcond=None)[0],{i,j} if beta else set()
def trial(seed):
    r=np.random.default_rng(23000+seed)
    a,b,c,d,f,g=r.permutation(n)
    s=r.choice([-1,1],3)
    def true(x,nonlinear):
        return .75*s[0]*x[:,a]+.18*s[1]*x[:,b]+(s[2]*.95*np.tanh(1.6*x[:,c]*x[:,d]) if nonlinear else 0)
    k=1024
    z=r.normal(size=k);noise=r.normal(size=k)*.45
    x=r.normal(size=(k,n))
    out={}
    for randomized in [False,True]:
        u=x.copy()
        if not randomized:u[:,f]=.85*z+np.sqrt(1-.85**2)*x[:,f]
        for nonlinear in [False,True]:
            y=true(u,nonlinear)+.8*z+noise
            target=true(test,nonlinear)
            X=np.c_[np.ones(k),u]
            inv=np.linalg.inv(X.T@X);w=inv@X.T@y
            resid=y-X@w
            se=np.sqrt(np.diag(inv@((X*resid[:,None]).T@(X*resid[:,None]))@inv)*k/(k-7))
            pred={'linear':test@w[1:]+w[0],'poly':poly(test)@np.linalg.lstsq(poly(u),y,rcond=None)[0]}
            pred['selected'],chosen=select(X,y)
            key=('do'  if randomized else 'obs')+('_interaction' if nonlinear else '_linear')
            if nonlinear:
                pred['net'],P=neural(u,y,seed)
                if seed==0:np.savez('native_cognition_230_'+key+'.npz',*P)
            def detect(mask):return [int(mask[b]),int(mask[f]),int(mask[g])]
            subset=(test[:,c]!=0)&(test[:,d]!=0)
            out[key]=dict(kept=int(bool(chosen)),correct_pair=int(chosen=={c,d}),fixed=detect(abs(w[1:])>.3),uncertainty=detect(abs(w[1:])>2.576*se[1:]),coverage=int(abs(w[b+1]-.18*s[1])<=2.576*se[b+1]),errors={m:[np.sqrt(np.mean((p-target)**2)),np.sqrt(np.mean((p-target)[subset]**2))] for m,p in pred.items()})
    return out
if __name__=='__main__':
    from multiprocessing import Pool
    with Pool(6) as pool:runs=pool.map(trial,range(120))
    for key in runs[0]:
        rows=[o[key] for o in runs]
        print(key,*[np.mean([row[m] for row in rows],0) for m in ['fixed','uncertainty','coverage','kept','correct_pair']])
        for m in rows[0]['errors']:print(m,np.mean([row['errors'][m] for row in rows],0))
    json.dump(dict(detection=['weak','confounded_null','ordinary_null'],errors=['all60','interaction_pair4'],runs=runs),open('native_cognition_230_results.json','w'))
