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

def train_head(seed,mode="attention",steps=1200):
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
    for t in range(1,steps+1):
        grads=forward(batch(r,r.choice(train,128),'train'),True)
        for l,(w,g) in enumerate(zip(params,grads)):
            m[l]=.9*m[l]+.1*g
            u[l]=.999*u[l]+.001*g*g
            w-=(.03 if l==4 else .01)*m[l]/(1-.9**t)/(np.sqrt(u[l]/(1-.999**t))+1e-8)
    return test,params

def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)

def experiment(seed):
    test,params=train_head(seed)
    empty,init=train_head(seed,steps=0)
    assert np.array_equal(test,empty)
    r=np.random.default_rng(seed+900)
    codes=unit(r.normal(size=(40,32)))
    attrs=2*bits[r.permutation(64)[:32]]-1
    def observe(ids):
        return unit(codes[ids]+r.normal(0,.13,(len(ids),32)))
    sums=[]; values=[]
    for _ in range(10):
        order=r.permutation(32)
        for i,x in zip(order,observe(order)):
            a=attrs[i]*np.where(r.random(6)<.1,-1,1)
            scores=unit(np.asarray(sums))@x if sums else []
            if len(scores) and max(scores)>=.55:
                j=np.argmax(scores)
                sums[j]+=x
                values[j]+=a
            else:
                sums.append(x.copy())
                values.append(a.copy())
    C=unit(np.array(sums))
    V=np.where(np.array(values)>0,1,-1)
    # Only paired observations are available to the transition learner.
    M=np.zeros((32,32))
    link=np.arange(len(C))
    def write(edges,ids,reps):
        for _ in range(reps):
            idx=r.permutation(ids)
            for x,y in zip(observe(idx),observe(edges[idx])):
                a,b=np.array([x,y])@C.T
                if min(a.max(),b.max())>=.55:
                    key,target=C[a.argmax()],C[b.argmax()]
                    link[a.argmax()]=b.argmax()
                    M[:]+=.45*np.outer(key,target-key@M)
    old=np.roll(np.arange(32),-1)
    write(old,np.arange(32),20)
    before=M.copy()
    changed=r.choice(32,8,replace=False)
    new=old.copy()
    new[changed]=old[np.roll(changed,1)]
    write(new,changed,8)
    ids=np.tile(np.arange(32),20)
    Q=observe(ids)
    accept=(Q@C.T).max(1)>=.55
    unknown=observe(np.tile(np.arange(32,40),80))
    out=dict(clusters=len(C),known_accept=accept.mean(),
             unknown_reject=((unknown@C.T).max(1)<.55).mean(),scores={})
    i,j,k=G[test].T
    perm=r.random((len(ids),6)).argsort(1)
    def answer(x,mode):
        W,b,v,c,R=init if mode=='untrained_head' else params
        if mode=='no_route': R=np.zeros_like(R)
        weights=np.exp(R-R.max(1,keepdims=True))
        z=np.take_along_axis(x,perm,1)
        routed=(z[:,None,:]*weights[:,perm].transpose(1,0,2)).sum(2)/weights.sum(1)
        f=np.concatenate([routed[:,:,None][:,[i,j],0].transpose(0,2,1),
                          np.broadcast_to(np.eye(3)[k],(len(ids),15,3))],2)
        return np.tanh(f@W+b)@v+c>=0
    for mode in ['slots','full','no_snap','no_memory','no_route','untrained_head','zero','frozen']:
        h=Q.copy()
        truth=ids.copy()
        for step in range(1,9):
            truth=new[truth]
            if mode=='slots': h=C[link[(h@C.T).argmax(1)]]
            elif mode not in ('no_memory','zero'):
                h=unit(h@(before if mode=='frozen' else M))
                if mode!='no_snap': h=C[(h@C.T).argmax(1)]
            if step not in (1,4,8): continue
            slot=(h@C.T).argmax(1)
            # Ground truth codes used for evaluation only.
            hit=((C[slot]@codes[:32].T).argmax(1)==truth)&accept
            a,b=attrs[truth][:,i],attrs[truth][:,j]
            y=np.choose(k,[a!=b,a+b==2,a+b>=0])
            if mode=='zero':
                pred=answer(np.zeros_like(V[slot]),'untrained_head')
                hit[:]=False
            else: pred=answer(V[slot],mode)
            correct=(pred==y)&accept[:,None]
            out['scores'][mode+str(step)]=[hit.mean(),correct.mean(),
                (hit[:,None]&correct).mean(),hit[np.isin(ids,changed)].mean(),
                hit[~np.isin(ids,changed)].mean()]
    return out

if __name__=='__main__':
    rows=[experiment(s) for s in range(5)]
    avg={k:np.mean([row[k] for row in rows]) for k in rows[0] if k!='scores'}
    avg['scores']={k:np.mean([row['scores'][k] for row in rows],0).tolist()
                   for k in rows[0]['scores']}
    report=dict(seeds=list(range(5)),columns=['entity','answer','joint','changed_start_entity','unchanged_start_entity'],mean=avg,raw=rows)
    with open('native_cognition_156_results.json','w') as f: json.dump(report,f,indent=2)
    print({k:v for k,v in avg.items() if k!='scores'})
    for k,v in avg['scores'].items():
        if k.endswith('8') or k in ('full1','full4','frozen1','slots1','slots4'): print(k,np.round(v,5))
