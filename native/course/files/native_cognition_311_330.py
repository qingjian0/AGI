"""NumPy CPU. Run in extracted directory. Training files 230-239. Tests 261_270 and installed colorsys.py."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,json,pathlib
grid=2*((np.arange(64)[:,None]>>np.arange(6))&1)-1.
def tasks(r,n,kind):
    a=r.random((n,6)).argsort(1)[:,:3]
    bits=(grid[:,a].transpose(1,0,2)>0).astype(int)
    if kind=='maj':y=bits.sum(2)>=2
    elif kind=='xor':y=bits.sum(2)%2
    elif kind=='and':y=bits.sum(2)==3
    elif kind=='mix':y=(bits[:,:,0]&bits[:,:,1])^bits[:,:,2]
    else:
        # training tables have 3 or 5 positives; held-out rules have 1 or 4
        tables=r.random((n,8)).argsort(1).argsort(1)<r.choice([3,5],(n,1))
        y=tables[np.arange(n)[:,None],bits@[1,2,4]]
    return 2.*y-1
import colorsys,hashlib
root=pathlib.Path(__file__).resolve().parent
read=lambda name:(root/('native_cognition_'+str(name)+'.py')).read_bytes()
trainbuf=[read(i) for i in range(230,240)]
tests={'project':read('261_270'),'stdlib':pathlib.Path(colorsys.__file__).read_bytes()}
def windows(buf):return np.lib.stride_tricks.sliding_window_view(np.frombuffer(buf,np.uint8),7)
bits=((np.arange(256)[:,None]>>np.arange(8))&1)*2.-1
def pack(a):return bits[a].reshape(*a.shape[:-1],48)
def init(seed):
    r=np.random.default_rng(seed)
    return [r.normal(0,.13,(48,96)),np.zeros(96),r.normal(0,.05,48),r.normal(0,.06,(48,256)),np.zeros(256)]
def encode(x,P,mode):
    W,b,g,_,_=P
    t=np.tanh(x@W+b)
    a,u,v,f=np.split(t,4,-1)
    h=np.concatenate([a,(u+v+f)/3 if mode=='add' else u*v*f],-1)
    z=h@g if mode!='uniform' else h[...,0]*0
    return t,h,z
def soft(z):
    e=np.exp(z-z.max(-1,keepdims=True))
    return e/e.sum(-1,keepdims=True)
def attention(h,z,s):
    return soft(h[:,s:]@h[:,:s].transpose(0,2,1)*.55+z[:,None,:s])
def batch(step,byte):
    r=np.random.default_rng(100000+step)
    if byte:
        a=windows(trainbuf[step%10])
        w=a[r.integers(len(a)-40,size=(10,1))+np.arange(40)]
        return pack(w[:,:,:6]),w[:,:,6].astype(int)
    y=tasks(r,10,'train')
    idx=r.random(y.shape).argsort(1)[:,:40]
    return np.repeat(grid[idx],8,axis=2),np.take_along_axis(y,idx,1)
def loss(P,data,byte,mode):
    x,y=data;s=32
    t,h,z=encode(x,P,mode)
    a=attention(h,z,s)
    q=h[:,s:];k=h[:,:s];labels=y[:,s:];n=labels.size
    D=np.zeros_like(h);dC=np.zeros_like(P[3]);dd=np.zeros_like(P[4])
    if byte:
        logits=q@P[3]+P[4];p=soft(logits)
        same=labels[:,:,None]==y[:,None,:s]
        raw=np.take_along_axis(p,labels[...,None],2)[:,:,0]
        prob=.8*raw+.2*(a*same).sum(2)
        L=-np.log(prob).mean()
        da=-.2*same/prob[...,None]/n
        dl=p.copy();np.put_along_axis(dl,labels[...,None],np.take_along_axis(p,labels[...,None],2)-1,2)
        dl*= (.8*raw/prob/n)[...,None]
        dC=q.reshape(-1,48).T@dl.reshape(-1,256);dd=dl.sum((0,1))
        D[:,s:]=dl@P[3].T
    else:
        hit=labels[:,:,None]==y[:,None,:s]
        prob=.02+.96*(a*hit).sum(2)
        L=-np.log(prob).mean()
        da=-.96*hit/prob[...,None]/n
    ds=a*(da-(a*da).sum(2,keepdims=True))
    D[:,s:]+=.55*ds@k
    D[:,:s]+=.55*ds.transpose(0,2,1)@q
    dz=ds.sum(1) if mode!='uniform' else np.zeros_like(z[:,:s])
    dg=(k*dz[...,None]).sum((0,1))
    D[:,:s]+=dz[...,None]*P[2]
    _,u,v,f=np.split(t,4,-1);l,r=np.split(D,2,-1)
    factors=[r/3]*3 if mode=='add' else [r*v*f,r*u*f,r*u*v]
    dt=np.concatenate([l]+factors,-1)*(1-t*t)
    return L,[x.reshape(-1,48).T@dt.reshape(-1,96),dt.sum((0,1)),dg,dC,dd]
def train(seed,mode):
    P=init(seed);m=[0]*5;v=[0]*5
    for step in range(1,601):
        G=[0]*5
        for byte,weight in [(False,.6),(True,1.)]:
            if mode==('rules' if byte else 'bytes'):continue
            _,grad=loss(P,batch(step,byte),byte,mode)
            G=[a+weight*b for a,b in zip(G,grad)]
        for j,g in enumerate(G):
            m[j]=.9*m[j]+.1*g;v[j]=.999*v[j]+.001*g*g
            P[j]-=.006*m[j]/(1-.9**step)/(np.sqrt(v[j]/(1-.999**step))+1e-8)
    return P
modes=['joint','add','uniform','rules','bytes']
def fit():
    weights={}
    for seed in range(3):
        for mode in modes:
            for j,p in enumerate(train(seed,mode)):weights[f'{mode}_{seed}_{j}']=p
            print(seed,mode,flush=True)
    np.savez_compressed('native_cognition_311_330_weights.npz',**weights)
def check():
    r=np.random.default_rng(4);errors=[]
    for mode in ['joint','add','uniform']:
        for byte in [True,False]:
            P=init(1);data=batch(17,byte);g=loss(P,data,byte,mode)[1]
            for w,d in zip(P,g):
                u=r.normal(size=w.shape);u/=np.linalg.norm(u)
                eps=1e-5;w+=eps*u;hi=loss(P,data,byte,mode)[0]
                w-=2*eps*u;lo=loss(P,data,byte,mode)[0];w+=eps*u
                errors.append(abs((hi-lo)/2/eps-(u*d).sum()))
    assert max(errors)<1e-6
    return max(errors)
def rules(P,mode,s,kind):
    r=np.random.default_rng(115);n=256
    y=tasks(r,n,'maj' if kind=='switch' else kind)
    idx=r.random(y.shape).argsort(1)
    if kind=='switch':
        fresh=tasks(r,n,'mix')
        np.put_along_axis(fresh,idx[:,:16],np.take_along_axis(y,idx[:,:16],1),1)
        y=fresh
    idx=idx[:,32-s:];y=np.take_along_axis(y,idx,1)
    _,h,z=encode(np.repeat(grid[idx],8,axis=2),P,mode)
    a=attention(h,z,s)
    pred=(a@y[:,:s,None])[:,:,0]>=0
    ok=pred==(y[:,s:]>0)
    return [float(ok.mean()),float(ok.all(1).mean())]
def byte_metrics(P,mode,buf,ctx):
    w=windows(buf);_,h,z=encode(pack(w[:,:6]),P,mode)
    y=w[:,6];i=np.arange(128,len(w));labels=y[i]
    p=soft(h[i]@P[3]+P[4]);out={}
    for s in [0,8,32,128]:
        if s:
            cache=np.zeros_like(p)
            for block in np.array_split(np.arange(len(i)),32):
                a=i[block];prev=a[:,None]-np.arange(1,s+1)
                assert (prev<a[:,None]).all()
                score=.55*np.einsum('nh,nth->nt',h[a],h[prev])+z[prev]
                np.add.at(cache,(block[:,None],y[prev]),soft(score))
            prob=.8*p+.2*cache
        else:prob=p
        assert np.allclose(prob.sum(1),1)
        out[str(s)]=[float(-np.log2(prob[np.arange(len(i)),labels]).mean()),float((prob.argmax(1)==labels).mean())]
    # Choose mixing weights with past log scores only. Continuous expert sharing.
    alpha=np.array([0,.01,.05,.2,.5,1.])
    weights=np.full(len(alpha),1/len(alpha))
    logs=[]
    for target,c,n in zip(labels,ctx,prob):
        mix=alpha@weights
        p=(1-mix)*c+mix*n
        logs.append([-np.log2(p[target]),float(p.argmax()==target),mix])
        weights*=((1-alpha)*c[target]+alpha*n[target])
        weights=.999*weights/weights.sum()+.001/len(alpha)
    half=(ctx+prob)*.5
    out['half']=[float(-np.log2(half[np.arange(len(i)),labels]).mean()),float((half.argmax(1)==labels).mean())]
    out['adaptive']=np.mean(logs,0).tolist()
    return out
def context(buf):
    # Smoothed byte counts, initialized with training files. Predict before writing.
    counts={};logs=[];probs=[]
    for data in trainbuf+[buf]:
        for t in range(6,len(data)):
            y=data[t];q=np.full(256,1/256)
            for j in range(4):
                key=data[t-j:t]
                a=counts.setdefault(key,np.zeros(256))
                q=(a+8*q)/(a.sum()+8);a[y]+=1
            if data is buf and t>=134:probs.append(q);logs.append([-np.log2(q[y]),q.argmax()==y])
    return np.mean(logs,0).tolist(),np.array(probs)
def evaluate():
    weights=np.load('native_cognition_311_330_weights.npz')
    ctx={k:context(b) for k,b in tests.items()}
    out=dict(gradient_error=check(),baseline={k:v[0] for k,v in ctx.items()},
             hashes={k:hashlib.sha256(b).hexdigest() for k,b in tests.items()},models={})
    for mode in modes:
        for seed in range(3):
            key=f'{mode}_{seed}';P=[weights[f'{key}_{j}'] for j in range(5)]
            row=out['models'][key]={'parameters':sum(p.size for p in P)}
            if mode!='bytes':
                row['rules']={k:{str(s):rules(P,mode,s,k) for s in [8,16,32]} for k in ['train','maj','xor','mix','and','switch']}
            if mode!='rules':row['byte']={k:byte_metrics(P,mode,buf,ctx[k][1]) for k,buf in tests.items()}
    with open('native_cognition_311_330_results.json','w') as f:json.dump(out,f,indent=2)
    print(out['gradient_error'],out['baseline'])
    for mode in modes:
        rows=[out['models'][f'{mode}_{j}'] for j in range(3)]
        if mode!='bytes':print(mode,'rules',np.round(np.mean([[v['32'][0] for v in a['rules'].values()] for a in rows],0),4))
        if mode!='rules':print(mode,'bpb',np.round(np.mean([[[v[0] for v in b.values()] for b in a['byte'].values()] for a in rows],0),4))
if __name__=='__main__':
    fit();evaluate()
