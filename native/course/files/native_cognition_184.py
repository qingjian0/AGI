"""CPU NumPy. OPENBLAS_NUM_THREADS=1 python3 native_cognition_184.py"""
import numpy as np,json,time
D=16;B=512
def norm(k):return k/np.maximum(np.linalg.norm(k,axis=1,keepdims=True),1e-10)
def fit(seed,n):
    r=np.random.default_rng(200+seed)
    K=norm(r.normal(size=(n,D)));init=K.copy()
    W=K.copy();group=K.copy()
    mask=np.arange(n)[:,None]%4==np.arange(D)//4
    group=norm(group*mask)
    for t in range(400):
        for k,m in [(K,1),(group,mask)]:
            # Minimize off-diagonal squared correlations with unit row norm.
            grad=k@(k.T@k)-k
            k[:]=norm((k-.2*D/n*grad)*m)
        x=r.choice([-1.,1.],(128,n));h=np.tanh(x@W)
        e=(h@W.T-x)/len(x)
        W-=.03*D/n*(e.T@h+x.T@((e@W)*(1-h*h)))
    return init,K,group,W
def run(seed,n):
    init,K,G,W=fit(seed,n)
    r=np.random.default_rng(seed+1000)
    z=r.choice([-1.,1.],(B,n));order=r.random(z.shape).argsort(1)
    j=np.arange(B);idx=r.integers(n,size=B);new=z.copy();new[j,idx]*=-1
    keep=np.arange(n)!=idx[:,None];old=order[:,:n//4];late=order[:,-n//4:]
    result={}
    for name,k in [('random',init),('frame',K),('group',G),('slots',None),('grow',None),('verify',K),('mlp',W),('packed',None)]:
        start=time.process_time();d=D
        if name=='packed':
            d=0
            store=np.zeros((B,n//8),dtype=np.uint8)
            def bitwrite(i,y):
                bit=(1<<(i%8)).astype(np.uint8)
                store[j,i//8]=(store[j,i//8]&~bit)|((y>0)*bit)
            def unpack():return 2.*np.unpackbits(store,axis=1,bitorder='little')-1
            for i in order.T:bitwrite(i,z[j,i])
            a=unpack();bitwrite(idx,new[j,idx]);b=unpack()
        elif name=='mlp':
            a=np.tanh(z@W)@W.T;b=np.tanh(new@W)@W.T
        else:
            mem=np.zeros((B,d))
            def write(i,y):
                nonlocal mem,d
                if name in ('slots','grow'):
                    if name=='grow' and i.max()>=d:
                        while i.max()>=d:d*=2
                        mem=np.pad(mem,((0,0),(0,d-mem.shape[1])))
                    mem[j,i%d]=y
                else:
                    v=k[i];mem+=v*(y-(v*mem).sum(1))[:,None]
            def read():
                return mem[:,np.arange(n)%d] if k is None else mem@k.T
            for i in order.T:write(i,z[j,i])
            a=read();write(idx,new[j,idx]);b=read()
        if name=='verify':
            for v,truth in [(a,z),(b,new)]:
                q=np.abs(v).argsort(1)[:,:n//4]
                v[j[:,None],q]=truth[j[:,None],q]
        cpu=time.process_time()-start
        a=np.sign(a);b=np.sign(b);hit=a==z
        result[name]=[hit.mean(),hit[j[:,None],old].mean(),hit[j[:,None],late].mean(),
          (b[j,idx]==new[j,idx]).mean(),(a[keep]!=b[keep]).mean(),(b[keep]==new[keep]).mean(),
          hit.all(1).mean(),d,cpu*1000,n//4 if name=='verify' else 0,n//8 if name=='packed' else 8*d]
        if name in ('grow','packed'):assert hit.all() and (b==new).all()
    if seed==0:np.savez(f'/tmp/keys184_{n}.npz',frame=K,group=G,mlp=W)
    return result
raw={n:[run(s,n) for s in range(5)] for n in [16,32,64,128]}
avg={n:{k:np.mean([r[k] for r in rows],0).tolist() for k in rows[0]} for n,rows in raw.items()}
for k in avg[16]:print(k,np.round([avg[n][k][0] for n in raw],4),np.round(avg[128][k],5))
np.savez("native_cognition_184_seed0.npz",**{f"{key}_{n}":v for n in raw for key,v in np.load(f"/tmp/keys184_{n}.npz").items()})
with open('native_cognition_184_results.json','w') as f:json.dump(dict(seeds=list(range(5)),batch=B,columns=['read','old_quarter','last_quarter','rewrite','other_flip','other_correct','all_correct','state_floats','cpu_ms_batch','external_reads_per_pass','state_payload_bytes'],mean=avg,raw=raw),f,indent=2)
