"""NumPy. Requires native_cognition_221_weights.npz in working directory."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,json
A=np.load('native_cognition_221_weights.npz')
def data(seed,n,change):
    r=np.random.default_rng(seed)
    x=r.uniform(1,11,(72,n,4));u=(x-6)/5
    t=r.uniform(7,8.5,(1,n,1));w=r.uniform(1,2.8,(1,n,1));p=r.uniform(0,6.28,(1,n,1))
    clean=x+2+2*np.maximum(x-t,0)+1.25*np.sin(w*x+p)
    lo=r.integers(16,25,n);hi=r.integers(45,54,n)
    j=np.arange(72)[:,None];changed=(j>=lo)&(j<hi)
    d=r.choice([-1,1],(2,n,1))*r.uniform(2,4,(2,n,1))
    clean+=change*changed[:,:,None]*(d[0]*u+d[1])
    y=clean+r.normal(size=x.shape)
    masks=[np.ones_like(changed),j<lo,(j>=lo)&(j<lo+4),changed&(j>=lo+4),(j>=hi)&(j<hi+4),j>=hi+4]
    return u,y,clean,masks
def residuals(dataset,seed):
    u,y,clean,masks=dataset
    W,V,L,B=[A[f'ols_init_{seed}_{j}'] for j in range(4)]
    r=y-(L[0]*u+L[1]);f=.4*np.tanh(u[...,None]*B[0]+B[1])
    h=np.zeros((u.shape[1],32));pred=[]
    for a,b,c in zip(u,r,f):
        pred.append(((h@V)[:,None,:]*c).sum(2)+L[0]*a+L[1])
        s=np.c_[h,(c*b[...,None]).sum(1)/3,c.sum(1)/2,np.ones(len(h))]
        z=s@W;h+=(np.tanh(z[:,:32])-h)/(1+np.exp(-z[:,32:]))
    return np.stack([u,np.ones_like(u)],-1),y-pred,clean-pred,masks
def online(X,Y,mode,P=None):
    n=X.shape[1];theta=np.zeros((n,2));slow=theta.copy()
    C=np.tile(np.eye(2),(n,1,1))*4
    out=[];energy=np.zeros(n)
    for x,y in zip(X,Y):
        pred=(x*theta[:,None,:]).sum(2);out.append(pred)
        e=y-pred
        g=(x*e[:,:,None]).mean(1)
        if mode=='sgd':theta+=.32*g
        if mode=='dual':
            slow+=.045*(x*(y-(x*slow[:,None,:]).sum(2))[:,:,None]).mean(1)
            theta+=.55*g+.08*(slow-theta)
        if mode=='gate':
            z=np.c_[np.ones(n),np.log1p((e*e).mean(1)),np.abs(e.mean(1)),energy]
            rate=1/(1+np.exp(-np.clip(z@P,-20,20)))
            theta+=rate[:,None]*g
            energy=.7*energy+.3*z[:,1]
        if mode in ('rls','forget'):
            if mode=='forget':
                C/=np.where((e*e).mean(1)>5,.18,.98)[:,None,None]
            for a,b in zip(x.transpose(1,0,2),y.T):
                v=(C*a[:,None,:]).sum(2)
                k=v/(1+(a*v).sum(1,keepdims=True))
                theta+=k*(b-(theta*a).sum(1))[:,None]
                C-=k[:,:,None]*v[:,None,:]
    return np.array(out)
def fit_gate():
    r=np.random.default_rng(222)
    dev=[residuals(data(22200+i,48,i%2),i%3) for i in range(4)]
    def loss(P):return np.mean([np.mean((online(x,y,'gate',P)-y)**2) for x,y,_,_ in dev])
    P=r.normal(size=4);best=loss(P)
    for scale in [1,.4,.15]:
        for _ in range(32):
            p=P+r.normal(size=4)*scale;l=loss(p)
            if l<best:P,best=p,l
    return P
if __name__=='__main__':
    P=fit_gate();print(P)
    results=dict(gate=P.tolist(),columns=['all','pre','first16','later','return16','recovered'])
    for change in [0,1]:
        D=data(32200,240,change)
        groups={}
        for i in range(3):
            x,y,t,masks=residuals(D,i)
            for mode in ['fixed','sgd','rls','forget','dual','gate']:
                pred=online(x,y,mode,P)
                yy=y.copy();yy[20:]+=10
                assert np.allclose(online(x,yy,mode,P)[:21],pred[:21])
                err=((t-pred)**2).mean(2)
                scores=[np.sqrt((err*m).sum(0)/m.sum(0)) for m in masks]
                groups.setdefault(mode,[]).append(np.stack(scores,1).tolist())
        for k,z in groups.items():print(change,k,np.round(np.mean(z,axis=(0,1)),4))
        results['shift' if change else 'stable']=groups
    json.dump(results,open('native_cognition_222_results.json','w'))
