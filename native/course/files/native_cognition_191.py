"""191. NumPy only. OPENBLAS_NUM_THREADS=1 python3 native_cognition_191.py"""
import time, resource,json
V=[sum(((j>>i)&1)<<j for j in range(16)) for i in range(4)]
M=65535
ops={'and':lambda a,b:a&b,'or':lambda a,b:a|b,'xor':lambda a,b:a^b,
     'nand':lambda a,b:M^(a&b),'eq':lambda a,b:M^(a^b),'nor':lambda a,b:M^(a|b)}
extra=list(ops)[2:]
def build(keys):
    layers=[dict.fromkeys(V,'base')];seen=set(V);attempts=0
    for n in range(1,4):
        d={}
        def add(z,k):
            nonlocal attempts
            attempts+=1
            if z not in seen:d.setdefault(z,k)
        for a,k in layers[-1].items():add(M^a,k)
        for i in range((n-1)//2+1):
            for a,u in layers[i].items():
                for b,v in layers[n-1-i].items():
                    for k in ['and','or']+keys:
                        add(ops[k](a,b),k if k in extra else u if u!='base' else v)
        seen.update(d);layers.append(d)
    return [(z,k) for d in layers for z,k in d.items()],attempts
import numpy as np
Z=np.array([z for z,_ in build(extra)[0]])
T=((Z[:,None]>>np.arange(16))&1).astype(np.int8)
def bits(z):return ((z[:,None]>>np.arange(16))&1).astype(float)
def sig(x):return 1/(1+np.exp(-np.clip(x,-40,40)))
def forward(P,obs,mode='full'):
    # 16 addressable slots, learned write strengths and shared read projection.
    w,r,b,v,c=P
    enc=np.column_stack([obs,abs(obs)])
    gate=sig(enc@w)
    if mode=="fixed_gate":gate=np.full_like(enc,.5)
    mem=enc*gate
    if mode=='no_memory':mem*=0
    h=np.tanh(mem@r+b)
    return sig(h@v+c),(enc,gate,mem,h)
def train(seed,rng,pool,unknown):
    n=128
    P=[rng.normal(0,.1,(32,32)),rng.normal(0,.2,(32,64)),np.zeros(64),rng.normal(0,.1,(64,34)),np.zeros(34)]
    m=[0]*5;u=[0]*5
    for t in range(1,1201):
        unk=rng.random(n)<.2
        z=np.where(unk,rng.choice(unknown,n),np.where(rng.random(n)<.5,rng.choice(Z[pool[:32]],n),rng.choice(Z[pool[32:]],n)))
        y=bits(z);mask=rng.random(y.shape).argsort(1)<rng.integers(10,17,(n,1))
        p,(enc,g,mem,h)=forward(P,(2*y-1)*mask)
        err=((p[:,:16]>.5)!=y)&~mask
        # Supervised targets: unknown, and whether the current decision is correct.
        safe=np.where(p[:,32]>.5,unk,~unk&~err.any(1))
        target=np.column_stack([y,err,unk,safe])
        d=(p-target)/n
        d[:,:16]*=~mask;d[:,16:32]*=~mask
        dh=(d@P[3].T)*(1-h*h)
        grads=[enc.T@((dh@P[1].T)*enc*g*(1-g)),mem.T@dh,dh.sum(0),h.T@d,d.sum(0)]
        for i,grad in enumerate(grads):
            m[i]=.9*m[i]+.1*grad;u[i]=.999*u[i]+.001*grad**2
            P[i]-=.006*m[i]/(1-.9**t)/(np.sqrt(u[i]/(1-.999**t))+1e-8)
    return P
def run(seed):
    rng=np.random.default_rng(seed);ids=rng.permutation(len(Z))
    outside=rng.permutation(np.setdiff1d(np.arange(65536),Z))
    P=train(seed,rng,ids[:1096],outside[:6000])
    y=bits(np.r_[rng.choice(Z[ids[:32]],600),rng.choice(Z[ids[1096:]],600),outside[6000:6300]])
    seen=rng.random(y.shape).argsort(1)<10
    # Replay 187 training for identical RNG state and neural query baseline.
    mass=np.full(65536,.2/len(outside))
    mass[Z]=.4/(len(Z)-32)
    mass[Z[ids[:32]]]=.4/32
    legal=np.zeros(65536,bool)
    legal[Z]=True
    answers=y.astype(int)@(1<<np.arange(16))
    initial=[]
    for a,row in zip(answers,seen):
        missing=np.flatnonzero(~row)
        initial.append(a ^ (bits(np.arange(64))[:,:6].astype(int)@(1<<missing)))
    c=np.array(initial)
    assert (legal[answers]==(np.arange(len(y))<1200)).all()
    out={}
    order=np.random.default_rng(900+seed).random(y.shape)
    # Select transformations using positive training examples alone.
    train_z=Z[ids[:1096]]
    held=Z[ids[1096:]]
    # Hide column identities. Infer graph degree from largest mean rank gap.
    shuffle=np.random.default_rng(3000+seed).permutation(16)
    rows=bits(train_z)[:,shuffle].astype(int)
    x=2*rows-1
    corr=x.T@x
    np.fill_diagonal(corr,-100000)
    rank=np.sort(corr)[:,1:][:,::-1].mean(0)
    k=int(np.argmax(-np.diff(rank))+1)
    g=corr.argsort(1).argsort(1)>=16-k
    def search(path,left):
        i=len(path)
        if not left:
            yield path
            return
        for j in left:
            if all(g[i,u]==g[j,v] and g[u,i]==g[v,j] for u,v in enumerate(path)):
                yield from search(path+[j],left-{j})
    perms=np.array(list(search([],set(range(16)))))
    weights=1<<shuffle
    a=np.array([rows[:,p]@weights for p in perms])
    hit=np.isin(a,train_z).mean(1)
    out['graph']=[k,len(perms),int((hit>=.5).sum())]
    closure=train_z
    while True:
        u=bits(closure)[:,shuffle].astype(int)
        expanded=np.unique(np.concatenate([closure]+[u[:,p]@weights for p in perms[hit>=.5]]))
        if len(expanded)==len(closure):break
        closure=expanded
    # Exploratory family: XOR translations. Fit on 850, rank on 246.
    fit_z,val=train_z[:850],train_z[850:]
    freq=np.bincount((fit_z[:,None]^fit_z).ravel(),minlength=65536)
    freq[0]=0
    masks=freq.argsort()[-8:][::-1]
    scores=np.isin(val[:,None]^masks,fit_z).mean(0)
    chosen=masks[scores.argmax()]
    combined=np.union1d(closure,closure^chosen)
    unchecked=np.union1d(closure,(closure[:,None]^masks).ravel())
    missing=np.setdiff1d(held,closure)
    out['discovery']=[int(chosen),scores.max(),len(missing),int(np.isin(missing,combined).sum()),len(np.setdiff1d(combined,Z)),len(np.setdiff1d(unchecked,Z))]
    if seed==0:
        np.savez_compressed('native_cognition_191_seed0.npz',fit=fit_z,val=val,masks=masks,scores=scores,chosen=chosen,closure=closure,combined=combined)
    for mode,candidates in [('closure',closure),('combined',combined),('unchecked',unchecked),('oracle',Z)]:
        support=np.unique(candidates)
        if mode!='oracle':
            legal=np.zeros(65536,bool)
            legal[support]=True
            mass=np.full(65536,.2/(65536-len(support)))
            mass[support]=.4/(len(support)-32)
            mass[train_z[:32]]=.4/32
        else:
            legal=np.isin(np.arange(65536),Z)
            mass=np.where(legal,.4/(len(Z)-32),.2/len(outside))
            mass[train_z[:32]]=.4/32
        out[mode+'_audit']=[len(support),legal[held].mean(),legal[outside].mean(),int((hit>=.5).sum())]
        states=c.copy()
        mask=seen.copy()
        paths=[]
        for t in range(7):
            w=mass[states]
            w=w/w.sum(1,keepdims=True)
            known=w*legal[states]
            pred=states[np.arange(len(y)),known.argmax(1)]
            prob=known.max(1)
            reject=1-known.sum(1)
            paths.append((pred,prob,reject))
            if t==6:break
            if mode=='random':score=order
            elif mode=='neural':score=forward(P,(2*y-1)*mask)[0][:,16:32]
            else:
                # Binary outcome entropy is largest closest to p=0.5.
                score=-abs(((states[:,:,None]>>np.arange(16))&1).__mul__(w[:,:,None]).sum(1)-.5)
            q=np.where(mask,-np.inf,score).argmax(1)
            i=np.arange(len(y))
            assert not mask[i,q].any()
            mask[i,q]=True
            keep=((states>>q[:,None])&1)==y[i,q,None]
            states=states[keep].reshape(len(y),-1)
        for cut in [.90,.98,.999,1.0]:
            pred,p,r=np.array(paths).transpose(1,0,2)
            stop=(np.maximum(p,r)>=cut)
            assert stop[-1].all()
            t=stop.argmax(0)
            j=(t,np.arange(len(y)))
            abstain=r[j]>p[j]
            ok=(np.arange(len(y))<1200)&(pred[j]==answers)&~abstain
            assert not ok[1200:].any()
            out[mode+str(cut)]=[ok[:1200].mean(),ok[:600].mean(),ok[600:1200].mean(),abstain[:1200].mean(),abstain[1200:].mean(),t.mean()]
    print(out["discovery"])
    return out
raw=[run(s) for s in range(5)]
mean={k:np.mean([d[k] for d in raw],0).tolist() for k in raw[0]}
for k,v in mean.items():print(k,np.round(v,5))
with open('native_cognition_191_results.json','w') as f:
    json.dump(dict(discovery_columns=["mask","val_overlap","missing","recovered","invalid","invalid_all8"],graph_columns=['degree','permutations','selected'],audit=['support','heldout_coverage','outside_inclusion','selected_count'],columns=['known_exact','cached_exact','heldout_exact','false_reject','outside_reject','queries'],mean=mean,raw=raw),f,indent=2)
