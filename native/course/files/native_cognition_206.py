"""Python 3 + NumPy. Run python3 native_cognition_206.py"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,json
def sample(r,n,p,ordered=False):
    h=r.permutation(np.arange(n)%3)
    a=np.tile(np.arange(16)%2,(n,1))
    if ordered:a.sort(axis=1)
    else:a=np.take_along_axis(a,r.random(a.shape).argsort(1),1)
    prob=np.where(h[:,None]==np.arange(2),p,.5)
    y=r.random(a.shape)<np.take_along_axis(prob,a,1)
    return np.eye(4)[2*a+y],h,prob,(r.random(prob.shape)<prob).astype(float)
def soft(z):
    p=np.exp(z-z.max(1,keepdims=True));return p/p.sum(1,keepdims=True)
def run(seed,mode):
    r=np.random.default_rng(seed);init=np.random.default_rng(506+seed)
    rec=mode in ('rnn','joint')
    slot=mode in ('slots','dual','joint')
    width={'slots':50,'set':50,'dual':35,'rnn':18,'joint':16}[mode]
    dim=4+(4 if slot and mode!='slots' else 0)
    W=init.normal(0,.2,(dim+width*rec,width))
    if rec:W[-width:]=np.eye(width)*.85
    V=init.normal(0,.2,(width+1,5))
    def forward(x):
        n=len(x);hist=[];state=np.zeros((n,width))
        counts=x.cumsum(1)/8
        if rec:
            for t in range(16):
                f=np.column_stack([x[:,t],counts[:,t],state] if slot else [x[:,t],state])
                state=np.tanh(f@W);hist.append((f,state))
        else:
            z=counts[:,-1]
            # Set sum and slot frequency encode identical information with different scale.
            f={'set':z*2,'slots':z,'dual':np.c_[z,z**2]}[mode]
            state=np.tanh(f@W);hist=[(f,state)]
        g=np.c_[state,np.ones(n)];log=g@V
        return soft(log[:,:3]),1/(1+np.exp(-log[:,3:])),g,hist
    m=[0,0];u=[0,0]
    for t in range(1,801):
        x,h,_,target=sample(r,96,.9)
        p,e,g,hist=forward(x)
        p[np.arange(len(x)),h]-=1
        d=np.c_[p,e-target]/len(x)
        dh=d@V[:-1].T;dw=0
        for f,state in hist[::-1]:
            ds=dh*(1-state**2);dw+=f.T@ds
            if rec:dh=ds@W[-width:].T
        for j,(w,grad) in enumerate([(W,dw),(V,g.T@d)]):
            m[j]=.9*m[j]+.1*grad;u[j]=.999*u[j]+.001*grad**2
            w-=.005*m[j]/(1-.9**t)/(np.sqrt(u[j]/(1-.999**t))+1e-8)
    if seed==0:weights[mode+'_W']=W;weights[mode+'_V']=V
    out={'parameters':W.size+V.size}
    for strength in [.9,.7]:
        x,h,prob,_=sample(np.random.default_rng(seed+1000),3000,strength)
        for name,xx in [('mixed',x),('sorted',np.take_along_axis(x,(x.argmax(2)//2).argsort(1)[:,:,None],1))]:
            assert np.array_equal(xx.sum(1),x.sum(1))
            p,e,*_=forward(xx)
            if name=='mixed':first=p.argmax(1)
            out[str(strength)+name]=[(p.argmax(1)==h).mean(),((e-prob)**2).mean(),(first!=p.argmax(1)).mean()]
        hits=x.sum(1)[:,1::2]
        likelihood=hits*np.log(strength/.5)+(8-hits)*np.log((1-strength)/.5)
        posterior=soft(np.c_[likelihood,np.zeros(len(x))])
        out[str(strength)+'oracle']=[(posterior.argmax(1)==h).mean(),((.5+(strength-.5)*posterior[:,:2]-prob)**2).mean(),0]
    return out
weights={}
modes=['set','slots','dual','rnn','joint']
raw={m:[run(i,m) for i in range(5)] for m in modes}
mean={m:{k:np.mean([v[k] for v in rows],0).tolist() for k in rows[0]} for m,rows in raw.items()}
for m in modes:print(m,mean[m]['parameters'],np.round(list(mean[m].values())[1:],5))
np.savez('native_cognition_206_seed0.npz',**weights)
with open('native_cognition_206_results.json','w') as f:json.dump(dict(columns=['accuracy','probability_mse','changed_by_order'],mean=mean,raw=raw),f,indent=2)
