"""NumPy CPU. Known baseline x+2 subtracted. Only residuals stored.
Stage boundaries supplied; no stage labels provided to selectors."""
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
def run(seed):
    r=np.random.default_rng(seed)
    t=r.uniform(7,8.5);w=r.uniform(1,2.8);p=r.uniform(0,6.28)
    pairs=[(0,0),(1,0),(0,1),(1,1),(0,0),(1,-1)]
    banks={1:[],2:[]};history=[];results=[]
    test=np.linspace(1.01,10.99,201);B=features(test)
    for a,b in pairs:
        def f(x):return a*2*np.maximum(x-t,0)+b*1.25*np.sin(w*x+p)
        x=r.uniform(1,11,40); y=f(x)+r.normal(size=40)
        A=features(x[:6]); target=f(test)
        short=fit(x[:6],y[:6])
        options={'fresh':[short],'last':history[-1:] or [short],
                 'fifo2':history[-2:]+[short],'fifo4':history[-4:]+[short]}
        for size,bank in banks.items():
            options['parts'+str(size)]=[short]+[[(i,s*c) for (i,c),s in zip(bank,signs) if s] for signs in itertools.product([0,1,-1],repeat=len(bank))]
        options["guard6"]=options["parts2"]
        def greedy(xx,yy,m):
            return m+fit(xx,yy-pred(features(xx),m))
        options["fresh_two"]=[greedy(x[:6],y[:6],short)]
        row={}
        for name,opts in options.items():
            chosen=min(opts,key=lambda m:np.sum((pred(A,m)-y[:6])**2)+(2*len(m) if name=="guard6" else 0))
            row[name]=float(np.mean((pred(B,chosen)-target)**2)**.5)
        full=fit(x,y)
        two=greedy(x,y,full)
        row["end_two"]=float(np.mean((pred(B,two)-target)**2)**.5)
        expanded=options['parts2'][1:]+[full]
        C=features(x)
        best=min(expanded,key=lambda m:np.sum((pred(C,m)-y)**2))
        row['end_parts2']=float(np.mean((pred(B,best)-target)**2)**.5)
        row['end_fresh']=float(np.mean((pred(B,full)-target)**2)**.5)
        guard=min(expanded+[two],key=lambda m:np.sum((pred(C,m)-y)**2)+2*len(m))
        row["end_guard"]=float(np.mean((pred(B,guard)-target)**2)**.5)
        history.append(full)
        # Preserve first accepted template of each type. FIFO when full.
        for size,bank in banks.items():
            if full and all(grid[i][0]!=grid[full[0][0]][0] for i,c in bank):
                bank.append(full[0]);del bank[:-size]
        row['bank_types']=''.join(grid[i][0] for i,c in banks[2])
        results.append(row)
    return results
runs=[run(s) for s in range(500)]
mean={k:np.mean([[o[k] for o in run] for run in runs],0).tolist() for k in runs[0][0] if k!='bank_types'}
for k,v in mean.items():print(k,np.round(v,4))
json.dump(dict(metric='RMSE',mean=mean,runs=runs),open('native_cognition_217_results.json','w'))
