"""NumPy. One-step observations. Fit coefficients without test labels."""
import numpy as np,json
names=['add','multiply','affine','quadratic','hinge','periodic']
grid=[(i,None) for i in range(4)]+[(4,t) for t in [-2,-1,0,1,2]]+[(5,t) for t in [4,5,6,7,8]]
def design(x,i,t):
    u=np.ones_like(x)
    if i==0:return x,u[:,None]
    if i==1:return 0,x[:,None]
    if i==2:return 0,np.c_[u,x]
    if i==3:return 0,np.c_[u,x,x*x]
    if i==4:return 0,np.c_[u,x,np.maximum(x-t,0)]
    return 0,np.c_[u,np.cos(2*np.pi*x/t),np.sin(2*np.pi*x/t)]
def apply(x,i,t,b):
    a,X=design(x,i,t)
    return a+X@b
def choose(x,y):
    scores=[]
    for i,t in grid:
        a,X=design(x,i,t)
        b=np.linalg.lstsq(X,y-a,rcond=None)[0]
        mse=np.mean((y-a-X@b)**2)
        bic=len(x)*np.log(max(mse,1e-20))+(len(b)+int(t is not None))*np.log(len(x))
        scores.append((bic,mse,i,t,b))
    return [min(scores,key=lambda z:z[j])[2:] for j in [0,1]]
test=np.r_[np.linspace(-10,-5.01,200),np.linspace(5.01,10,200)]
def trial(seed,n,noise):
    r=np.random.default_rng(seed)
    rows=[]
    for i in range(6):
        t=[None,None,None,None,int(r.integers(-2,3)),int(r.integers(4,9))][i]
        b=np.array([[2],[1.6],[2,1.6],[2,1.6,.3],[2,1.6,-2],[2,1.6,-2]][i])*r.uniform(.75,1.25)
        x=r.uniform(-5,5,n)
        y=apply(x,i,t,b)+noise*r.normal(size=n)
        for j,u,c in choose(x,y):
            err=apply(test,j,u,c)-apply(test,i,t,b)
            rows.append([i,j,t,u,float(np.sqrt(np.mean(err**2)))])
    return rows
out=dict(names=names,columns=['true','selected','true_grid','fitted_grid','outside_RMSE'],order='alternating BIC, minimum training error per family')
for n,s in [(12,0),(12,.3),(48,.3)]:
    raw=[trial(seed,n,s) for seed in range(100)]
    out[str((n,s))]=raw
    for k in [0,1]:
        arr=np.array([a[k::2] for a in raw],float)
        ok=arr[:,:,0]==arr[:,:,1]
        print(n,s,k,ok.mean(),ok.mean(0),arr[:,:,4].mean())
def truth(x):return x+2+3*np.maximum(x-2,0)
x=np.arange(-5.,3.)
for step in range(2):
    i,t,b=choose(x,truth(x))[0]
    v=apply(np.array([5.]),i,t,b)[0]
    print(i,t,v)
    out['probe'+str(step)]=[x.tolist(),i,t,b.tolist(),v]
    x=np.append(x,4.)
off=[]
for seed in range(100):
    x=np.random.default_rng(seed).uniform(-5,5,48)
    f=lambda x: apply(x,5,6.5,[2,1.6,-2])
    i,t,b=choose(x,f(x))[0]
    off.append([i,t,float(np.sqrt(np.mean((apply(test,i,t,b)-f(test))**2)))])
out["period6.5"]=off
print(sum(z[0]==5 for z in off),np.mean([z[2] for z in off]))
json.dump(out,open('native_cognition_213_results.json','w'),indent=1)
