"""NumPy. Goal names two keys; no slot labels in training."""
import numpy as np, itertools, json
G=np.array([(i,j,k) for i,j in itertools.combinations(range(6),2) for k in range(3)])
bits=(np.arange(64)[:,None]>>np.arange(6))&1
def batch(r,ids,case):
    i,j,k=G[ids].T
    n=len(ids)
    x=2*(r.integers(2,size=(n,6)) if case=='train' else np.tile(bits,(n//64,1)))-1
    a,b=x[np.arange(n),i],x[np.arange(n),j]
    y=np.choose(k,[a!=b,(a+b)==2,(a+b)>=0]).astype(float)
    keys=np.tile(np.arange(6),(n,1))
    if case=='extra':
        keys=np.column_stack([keys,np.full((n,6),6)])
        x=np.column_stack([x,r.choice([-1,1],(n,6))])
    if case in ('shuffle','extra'):
        perm=r.random(keys.shape).argsort(1)
        keys,x=[np.take_along_axis(z,perm,1) for z in (keys,x)]
    return x,keys,np.stack([i,j],1),np.eye(3)[k],y

def run(seed,mode):
    r=np.random.default_rng(seed)
    test=3*np.arange(15)+r.permutation(np.arange(15)%3)
    train=np.setdiff1d(np.arange(45),test)
    dense=mode=='dense'
    W=r.normal(0,.3,(27 if dense else 5,32))
    b=np.zeros(32)
    v=r.normal(0,.2,32)
    c=np.zeros(1)
    R=r.normal(0,.02,(6,6))
    params=[W,b,v,c,R]
    m=[0]*5
    u=[0]*5
    def forward(data,learning):
        x,keys,q,op,y=data
        K=keys[:,None,:]
        raw=np.column_stack([R,np.zeros(6)])[q[:,:,None],K]
        if dense:
            z=np.column_stack([np.pad(x,((0,0),(0,12-x.shape[1]))),np.eye(6)[q].reshape(len(y),12),op])
            p=A=None
        else:
            if mode=='gate':
                p=1/(1+np.exp(-raw))
                p/=p.sum(2,keepdims=True)
            else:
                p=np.exp(raw-raw.max(2,keepdims=True))
                p/=p.sum(2,keepdims=True)
            A=p.copy()
            if mode=='sparse':
                A*=raw>=np.partition(raw,-2,axis=2)[:,:,-2,None]
                A/=A.sum(2,keepdims=True)
            if mode in ('hard','reward'):
                pick=(p.cumsum(2)<r.random((*p.shape[:2],1))).sum(2) if learning and mode=='reward' else raw.argmax(2)
                A=np.eye(x.shape[1])[pick]
            z=np.column_stack([(A*x[:,None,:]).sum(2),op])
        h=np.tanh(z@W+b)
        logit=h@v+c
        if not learning:
            acc=(logit>=0)==y
            hit=None if dense else float((np.take_along_axis(keys,A.argmax(2),1)==q).all(1).mean())
            return [float(acc.mean()),float(acc.reshape(-1,64).all(1).mean()),hit]
        e=(1/(1+np.exp(-logit))-y)/len(y)
        dh=e[:,None]*v*(1-h*h)
        dr=np.zeros_like(R)
        if not dense:
            g=(dh@W.T)[:,:2,None]*x[:,None,:]
            d=p*(g-(p*g).sum(2,keepdims=True))
            if mode=='gate':
                d/=1+np.exp(raw)
            if mode=='reward':
                loss=np.logaddexp(0,logit)-y*logit
                d=(A-p)*(loss-loss.mean())[:,None,None]/len(y)
            np.add.at(dr,q.ravel(),d.reshape(-1,6))
        return [z.T@dh,dh.sum(0),h.T@e,e.sum(),dr]
    for t in range(1,1201):
        grads=forward(batch(r,r.choice(train,128),'train'),True)
        for l,(w,g) in enumerate(zip(params,grads)):
            m[l]=.9*m[l]+.1*g
            u[l]=.999*u[l]+.001*g*g
            w-=(.03 if l==4 else .01)*m[l]/(1-.9**t)/(np.sqrt(u[l]/(1-.999**t))+1e-8)
    return {case:forward(batch(np.random.default_rng(seed+88),np.repeat(test,64),case),False)
            for case in ('ordered','shuffle','extra')}

if __name__=='__main__':
    report={}
    for mode in ('dense','attention','gate','sparse','hard','reward'):
        rows=[run(s,mode) for s in range(5)]
        means={k:np.mean([a[k][:2 if mode=='dense' else 3] for a in rows],0).tolist() for k in rows[0]}
        report[mode]=dict(means=means,runs=rows)
        print(mode,means,flush=True)
    with open('native_cognition_155_results.json','w') as file:
        json.dump(dict(metrics=['accuracy','all_64_fixed_distractor_draws','both_keys_ordered'],results=report),file,indent=2)
