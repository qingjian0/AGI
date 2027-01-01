"""NumPy CPU, independent synthetic curriculum, run python3 native_cognition_253_260.py."""
import numpy as np,json,itertools
OPS=('and','or','xor')
def op(x,y,j):
    return (np.bitwise_and,np.bitwise_or,np.bitwise_xor)[j](x,y)
def generate(k,parents,ops):
    out={}
    for p in parents:
        used=p[::2]
        for b in range(k):
            if b in used:continue
            for j in ops:
                if len(p)==1 and p[0]>b:continue
                out[p+(j,b)]=None
    return list(out)
def codes(k,rules):
    x=((np.arange(2**k)[:,None]>>np.arange(k))&1).astype(np.int8)
    lib={(i,):x[:,i] for i in range(k)}
    for p in rules:
        if len(p)>1:lib[p]=op(lib[p[:-2]],x[:,p[-1]],p[-2])
    return x,lib
def episode(seed,k,kind,mode,temp=1.,prune=True):
    r=np.random.default_rng(seed)
    x,lib=codes(k,[])
    i,j,b=r.choice(k,3,replace=False)
    a,c={'train':(seed%3,seed%3),'mixed':(seed%3,(seed+1)%3),'majority':(0,1)}[kind]
    y=op(op(x[:,i],x[:,j],a),x[:,b],c)
    if kind=='majority':y=(x[:,[i,j,b]].sum(1)>=2).astype(np.int8)
    # All possible readings scored only by evaluator. Common noise by trial.
    proposals=r.integers(len(x),size=(48,32));noise=r.random(48)<.08
    base=list(lib);pool=base.copy();seen=[];obs=[];peak=k
    def rank():
        mat=np.stack([lib[p] for p in pool])
        err=(mat[:,seen]!=np.array(obs)).sum(1)
        loss=err*temp+np.array([len(p) for p in pool])*.35
        order=loss.argsort(kind='stable')
        return mat,err,loss,order
    def add(parents):
        nonlocal pool,peak
        unique={lib[p].tobytes() for p in pool}
        for p in generate(k,parents,range(3)):
            z=op(lib[p[:-2]],x[:,p[-1]],p[-2])
            if z.tobytes() not in unique:
                lib[p]=z;pool.append(p);unique.add(z.tobytes())
        peak=max(peak,len(pool))
    if mode=='exhaustive':
        add(base);add([p for p in pool if len(p)==3])
    trace=[]
    for t in range(48):
        if t in (8,16,24,32) and mode not in ('fixed','exhaustive'):
            mat,e,l,o=rank()
            if e.min()>.08*t or t==16:
                if t==8 or len(pool)==k:add(base)
                if t>=16:
                    mat,e,l,o=rank()
                    # Extend pairs that explain the data best. Try each unused input on the residual errors.
                    parents=[pool[z] for z in o if len(pool[z])==3][:10]
                    add(parents)
        mat,e,l,o=rank()
        if prune and t in (20,28,36) and mode not in ('fixed','exhaustive'):
            pool=[pool[z] for z in o[:48]]
            mat,e,l,o=rank()
        idx=proposals[t,0]
        if mode!='random' and t>=8:
            weights=np.exp(l.min()-l);weights/=weights.sum()
            probs=(weights[:,None]*mat[:,proposals[t]]).sum(0)
            idx=proposals[t,np.argmin(abs(probs-.5))]
        seen.append(idx);obs.append(y[idx]^noise[t])
        if t in (15,31,47):
            mat,e,l,o=rank();p=pool[o[0]];guess=lib[p]
            unseen=np.ones(len(y),bool);unseen[seen]=False
            trace.append([float((guess[unseen]==y[unseen]).mean()),int(np.array_equal(guess,y)),
                          len(set(p[::2])&{i,j,b})/3,len(pool),peak])
    return trace
def tables(seed,k,kind,active,variable=False):
    # Each triple has 8 unknown truth bits. Exact Bayesian updates with 8% noise.
    r=np.random.default_rng(seed)
    x,_=codes(k,[])
    i,j,b=r.choice(k,3,replace=False)
    y=op(op(x[:,i],x[:,j],seed%3),x[:,b],(seed+1)%3)
    if kind=='majority':y=(x[:,[i,j,b]].sum(1)>=2).astype(np.int8)
    if kind=='four':
        fourth=next(v for v in range(k) if v not in (i,j,b))
        y=x[:,i]^x[:,j]^x[:,b]^x[:,fourth]
    if kind=='novel':
        gen=np.random.default_rng(seed+909)
        while True:
            lut=gen.integers(2,size=8)
            if all((lut!=lut[np.arange(8)^bit]).any() for bit in [1,2,4]):break
        y=lut[x[:,[i,j,b]]@np.array([1,2,4])]
    proposals=r.integers(len(x),size=(48,32));noise=r.random(48)<.08
    sizes=range(1,5) if variable else [3]
    groups=[list(itertools.combinations(range(k),d)) for d in sizes]
    triples=sum(groups,[])
    keys=np.column_stack([x[:,v]@(2**np.arange(len(v))) for v in triples])
    n=len(triples);rows=np.arange(n)
    w=np.concatenate([np.full(len(g),1/len(g)/len(groups)) for g in groups])
    q=np.full((n,2**max(sizes)),.5);seen=[];trace=[]
    for t,options in enumerate(proposals):
        prob=(w*q[rows,keys[options]]).sum(1)
        idx=options[np.argmin(abs(prob-.5))] if active and t>=8 else options[0]
        seen.append(idx)
        observed=y[idx]^noise[t]
        key=keys[idx];old=q[rows,key]
        likelihood=np.where(observed,.92,.08)
        ev=old*likelihood+(1-old)*(1-likelihood)
        w*=ev;w/=w.sum()
        q[rows,key]=old*likelihood/ev
        if t in (15,31,47):
            top=w.argmax()
            guess=q[top,keys[:,top]]>.5
            unseen=np.ones(len(x),bool);unseen[seen]=False
            trace.append([float((guess[unseen]==y[unseen]).mean()),int(np.array_equal(guess,y)),
                (len(set(triples[top])&{i,j,b,fourth})/4 if kind=='four' else len(set(triples[top])&{i,j,b})/3),n,n])
    return trace,dict(inputs=list(triples[top]),probability=q[top].tolist(),posterior=w[top])
def extend(result):
    params=dict(np.load('native_cognition_253_260_weights.npz'))
    for k,kind in [(6,'mixed'),(10,'mixed'),(6,'majority'),(10,'novel'),(6,'four')]:
        label=str(k)+kind
        result['tests'].setdefault(label,{})
        for mode in ['table_random','table_active','unknown_size']:
            traces,rules=zip(*(tables(10000+100*k+s,k,kind,mode!='table_random',mode=='unknown_size') for s in range(64)))
            a=np.array(traces)
            params[label+mode]=np.array([z['inputs']+[-1]*(4-len(z['inputs']))+z['probability'] for z in rules])
            result['tests'][label][mode]=dict(mean=a.mean(0).tolist(),episodes=traces,rules=rules)
            print(label,mode,np.round(a.mean(0)[:,1],4),a.mean(0)[-1])
    np.savez('native_cognition_253_260_weights.npz',**params)
    result['columns']=['unqueried_accuracy','exact_full_truth_table','input_recall','active_candidates','peak_candidates']
    result['rounds']=[16,32,48]
    with open('native_cognition_253_260_results.json','w') as f:json.dump(result,f)
def run():
    # Fit evidence scale on same-operator rules only. Test different compositions.
    grid=[.35,1.,2.44,5.]
    scores=[np.mean([episode(100+s,6,'train','active',v)[-1][0] for s in range(48)]) for v in grid]
    temp=grid[int(np.argmax(scores))]
    np.savez('native_cognition_253_260_weights.npz',temperatures=grid,validation=scores,selected=temp)
    print(scores,temp,flush=True)
    result=dict(grid=grid,validation=scores,temp=temp,tests={})
    for k,kind in [(6,'mixed'),(10,'mixed'),(6,'majority')]:
        table=result['tests'][str(k)+kind]={}
        for mode in ['fixed','random','active','unpruned','exhaustive']:
            a=np.array([episode(10000+100*k+s,k,kind,mode,temp,mode!='unpruned') for s in range(64)])
            if mode=='random':baseline=a
            row=table[mode]=dict(mean=a.mean(0).tolist(),episodes=a.tolist())
            if mode=='active':
                diff=a[:,-1,0]-baseline[:,-1,0]
                row.update(delta=diff.mean(),se=diff.std(ddof=1)/8)
            print(k,kind,mode,np.round(a.mean(0)[-1],4),flush=True)
    extend(result)
if __name__=='__main__':run()
