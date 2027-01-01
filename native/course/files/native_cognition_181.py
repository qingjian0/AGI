"""NumPy CPU. Run OPENBLAS_NUM_THREADS=1 python3 native_cognition_181.py."""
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
def evaluate(P,y,seen,mode):
    n=len(y);j=np.arange(n);mask=seen.copy()
    res=np.zeros((n,5))
    for step in range(7):
        obs=(2*y[j]-1)*mask[j]
        p,_=forward(P,obs,mode)
        pred=np.where(mask[j],obs>0,p[:,:16]>.5)
        reject=(p[:,32]>.5)&(mode!='no_reject')
        done=(p[:,33]>.75)|(step==6)
        if mode=='fixed4':done=np.full(len(j),step==4)
        if mode=='fixed6':done=np.full(len(j),step==6)
        ok=(pred==y[j]).all(1)&~reject&(j<1200)
        res[j[done]]=np.column_stack([ok,reject,np.full(len(j),step),ok+.25*reject-.06*step,p[:,32]])[done]
        j=j[~done]
        if not len(j):break
        scores=p[~done,16:32]
        if mode=='fixed_order':scores=np.zeros_like(scores)
        if mode=='entropy':scores=-abs(p[~done,:16]-.5)
        q=np.where(mask[j],-np.inf,scores).argmax(1)
        assert not mask[j,q].any()
        mask[j,q]=True
    assert not len(j)
    return np.array([s.mean(0) for s in [res,res[:600],res[600:1200],res[1200:]]]).tolist()
def run(seed):
    rng=np.random.default_rng(seed);ids=rng.permutation(len(Z))
    outside=rng.permutation(np.setdiff1d(np.arange(65536),Z))
    start=time.perf_counter()
    P=train(seed,rng,ids[:1096],outside[:6000])
    train_s=time.perf_counter()-start
    if seed==0:np.savez('native_cognition_181_seed0.npz',*P,frequent=Z[ids[:32]],train=Z[ids[32:1096]])
    y=bits(np.r_[rng.choice(Z[ids[:32]],600),rng.choice(Z[ids[1096:]],600),outside[6000:6300]])
    seen=rng.random(y.shape).argsort(1)<10
    hidden_flip=np.where(seen,y,1-y)
    assert np.array_equal(forward(P,(2*y-1)*seen)[0],forward(P,(2*hidden_flip-1)*seen)[0])
    results={};times={}
    for mode in ['full','fixed_gate','no_memory','no_reject','fixed_order','entropy','fixed4','fixed6']:
        start=time.perf_counter()
        results[mode]=evaluate(P,y,seen,mode)
        times[mode]=time.perf_counter()-start
    return results,dict(train_seconds=train_s,test_seconds=times,params=sum(w.size for w in P))
if __name__=='__main__':
    rows=[run(s) for s in range(5)]
    avg={k:np.mean([row[0][k] for row in rows],0).tolist() for k in rows[0][0]}
    for k,v in avg.items():print(k,np.round(v if k=='full' else v[0],4),round(v[3][1],4))
    print(rows[0][1],resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    with open('native_cognition_181_results.json','w') as f:json.dump(dict(seeds=list(range(5)),columns=['exact','reject','queries','utility','mean_unknown_probability'],groups=['mixed','frequent','unseen','outside'],peak_rss_kib_linux=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,mean=avg,raw=rows),f,indent=2)
