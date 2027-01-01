"""NumPy. OPENBLAS_NUM_THREADS=1 python3 native_cognition_182.py"""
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
def read(P,y,mask):
    obs=(2*y-1)*mask
    p,(_,_,_,h)=forward(P,obs)
    q=np.where(mask,-1,p[:,16:32]).argmax(1)
    est=np.where(mask,obs>0,p[:,:16]>.5)
    x=np.column_stack([h,p[:,32:],mask.mean(1),np.ones(len(y))])
    return x,q,est
def step(x,m,A,reset=False):
    w,g,v=A
    if reset:m=m*0
    f=np.column_stack([x,m]);u=np.tanh(f@w);a=sig(f@g)
    h=m+a*(u-m)
    return h,np.column_stack([h,x[:,-1]])@v,(f,m,a,u,h)
def fit(P,r,y,known,aligned=False):
    mask=r.random(y.shape).argsort(1)<10;xs=[];rew=[]
    for t in range(7):
        x,q,est=read(P,y,mask);xs.append(x)
        rew.append(np.column_stack([known&(est==y).all(1),~known]))
        mask[np.arange(len(y)),q]=True
    X=np.array(xs);R=np.array(rew,float)
    if aligned:R[:,:,1]=.25
    A=[r.normal(0,.08,s) for s in [(92,24),(92,24),(25,3)]]
    mom=[0]*3;var=[0]*3
    for it in range(1,501):
        j=r.integers(len(y),size=96);m=np.zeros((96,24));path=[]
        for x in X[:,j]:
            m,val,c=step(x,m,A);path.append((val,c))
        D=[np.zeros_like(a) for a in A];dh=0;future=np.zeros(96)
        for t in reversed(range(7)):
            val,(f,m,a,u,h)=path[t]
            target=np.column_stack([R[t,j],future-.06])
            choice=val[:,:2 if t==6 else 3].argmax(1)
            future=target[np.arange(96),choice]
            e=(val-target)/672
            D[2]+=np.column_stack([h,np.ones(96)]).T@e
            dh=dh+e@A[2][:-1].T
            du=dh*a*(1-u*u);dg=dh*(u-m)*a*(1-a)
            D[0]+=f.T@du;D[1]+=f.T@dg
            dh=dh*(1-a)+du@A[0][-24:].T+dg@A[1][-24:].T
        for l,d in enumerate(D):
            mom[l]=.9*mom[l]+.1*d;var[l]=.999*var[l]+.001*d*d
            A[l]-=.004*mom[l]/(1-.9**it)/(np.sqrt(var[l]/(1-.999**it))+1e-8)
    return A
def write(m,K,b,i,z):
    k=K[i]
    return m+k*(sig(b[i])*(z-(k*m).sum(1)))[:,None]
def learn(seed,d):
    r=np.random.default_rng(seed+100)
    K=r.normal(0,1/np.sqrt(d),(16,d));b=np.zeros(16)
    init=K.copy();mom=[0,0];var=[0,0]
    for t in range(1,351):
        m=np.zeros((64,d));target=np.zeros((64,16));path=[]
        for _ in range(20):
            i=r.integers(16,size=64);z=r.choice([-1.,1.],64)
            target[np.arange(64),i]=z
            path.append((m,i,z));m=write(m,K,b,i,z)
        err=(m@K.T-target)/target.size
        dk=err.T@m;db=np.zeros_like(b);g=err@K
        for old,i,z in reversed(path):
            k=K[i];a=sig(b[i]);res=z-(old*k).sum(1);u=(g*k).sum(1)
            np.add.at(dk,i,(a*res)[:,None]*g-(u*a)[:,None]*old)
            np.add.at(db,i,u*res*a*(1-a))
            g=g-(a*u)[:,None]*k
        for l,(p,grad) in enumerate([(K,dk),(b,db)]):
            mom[l]=.9*mom[l]+.1*grad;var[l]=.999*var[l]+.001*grad**2
            p-=.01*mom[l]/(1-.9**t)/(np.sqrt(var[l]/(1-.999**t))+1e-8)
    return K,b,init
def probe(seed,K,b):
    r=np.random.default_rng(seed+333);n=2000
    z=r.choice([-1,1],(n,16));m=np.zeros((n,K.shape[1]))
    for i in r.permutation(16):m=write(m,K,b,np.full(n,i),z[:,i])
    before=np.sign(m@K.T);i=r.integers(16,size=n);j=np.arange(n)
    m=write(m,K,b,i,-z[j,i]);after=np.sign(m@K.T)
    keep=np.arange(16)!=i[:,None]
    return [(before==z).mean(),(after[j,i]==-z[j,i]).mean(),(after[keep]!=before[keep]).mean(),(after[keep]==z[keep]).mean()]
def test(P,A,y,seen,K,b,mode):
    mask=seen.copy();j=np.arange(len(y));m=np.zeros((len(j),24));out=np.zeros((len(j),4))
    mem=np.zeros((len(j),K.shape[1]))
    for ids in np.nonzero(seen)[1].reshape(len(j),10).T:
        mem=write(mem,K,b,ids,2*y[j,ids]-1)
    for t in range(7):
        obs=(2*y[j]-1)*mask[j] if mode in ('181','182') else np.sign(mem@K.T)*mask[j]
        p,(_,_,_,h)=forward(P,obs)
        q=np.where(mask[j],-1,p[:,16:32]).argmax(1)
        est=np.where(mask[j],obs>0,p[:,:16]>.5)
        x=np.column_stack([h,p[:,32:],mask[j].mean(1),np.ones(len(j))])
        m,v,_=step(x,m,A)
        act=v[:,:2 if t==6 else 3].argmax(1)
        if mode=='181':act=np.where((x[:,65]>.75)|(t==6),x[:,64]>.5,2)
        reject=act==1;ok=(act==0)&(est==y[j]).all(1)&(j<1200)
        go=act==2
        out[j[~go]]=np.column_stack([ok,reject,np.full(len(j),t),ok+.25*reject-.06*t])[~go]
        j=j[go];m=m[go];mem=mem[go]
        if not len(j):break
        ids=q[go];assert not mask[j,ids].any()
        mask[j,ids]=True
        if mode=='erase':mem*=0
        mem=write(mem,K,b,ids,2*y[j,ids]-1)
    return [s.mean(0).tolist() for s in [out,out[:1200],out[1200:]]]
def run(seed):
    rng=np.random.default_rng(seed);ids=rng.permutation(len(Z))
    outside=rng.permutation(np.setdiff1d(np.arange(65536),Z))
    P=train(seed,rng,ids[:1096],outside[:6000])
    y=bits(np.r_[rng.choice(Z[ids[:32]],600),rng.choice(Z[ids[1096:]],600),outside[6000:6300]])
    seen=rng.random(y.shape).argsort(1)<10
    ty=bits(np.r_[rng.choice(Z[ids[:32]],1600),rng.choice(Z[ids[32:1096]],1600),outside[:800]])
    A=fit(P,rng,ty,np.arange(4000)<3200)
    K,b,init=learn(seed,16)
    out={k:test(P,A,y,seen,K,b,k) for k in ('181','182','16')}
    frozen=[a.copy() for a in P]
    R=np.random.default_rng(seed+800)
    key=2*bits(np.arange(16))[:,:4]-1
    W=R.normal(0,.1,(4,4));params=P+[W]
    mm=[0]*6;vv=[0]*6
    # Jointly tune retrieval and predictor. Differentiate through all soft reads.
    for t in range(1,501):
        ids2=R.integers(len(ty),size=128);truth=ty[ids2];unk=ids2>=3200
        mask=R.random(truth.shape).argsort(1)<R.integers(10,17,(128,1))
        store=(2*truth-1)*mask
        q=key+R.normal(0,.25,key.shape)
        att=softmax(q@W@key.T)
        obs=(store@att.T)*mask
        p,(enc,g,mem,h)=forward(P,obs)
        err=((p[:,:16]>.5)!=truth)&~mask
        safe=np.where(p[:,32]>.5,unk,~unk&~err.any(1))
        d=(p-np.column_stack([truth,err,unk,safe]))/128
        d[:,:16]*=~mask;d[:,16:32]*=~mask
        dh=(d@P[3].T)*(1-h*h);dm=dh@P[1].T
        dg=dm*enc*g*(1-g);de=dm*g+dg@P[0].T
        do=(de[:,:16]+np.sign(obs)*de[:,16:]+2*(obs-store)/128)*mask
        da=do.T@store
        dw=q.T@(att*(da-(att*da).sum(1,keepdims=True)))@key
        grads=[enc.T@dg,mem.T@dh,dh.sum(0),h.T@d,d.sum(0),dw]
        for l,grad in enumerate(grads):
            mm[l]=.9*mm[l]+.1*grad;vv[l]=.999*vv[l]+.001*grad**2
            params[l]-=(.02 if l==5 else .0005)*mm[l]/(1-.9**t)/(np.sqrt(vv[l]/(1-.999**t))+1e-8)
    R.choice([-1,1],size=(len(y),16));R.integers(16,size=len(y))
    noise=R.normal(size=(len(y),16,4))
    views=np.stack([noise]+[R.normal(size=noise.shape) for _ in range(3)])
    stats={}
    for phase in ['baseline','joint']:
        if phase=='joint':
            tune(P,A,W,ty,R,key)
            if seed==0:np.savez('native_cognition_187_seed0.npz',*P,*A,W=W)
        for case in ['clean','noisy','shared']:
            score=0;count=np.zeros(noise.shape[:2]);done=np.zeros_like(count,bool)
            for t in range(4):
                z=views[0 if case=='shared' else t]
                score=score+((key+(0 if case=='clean' else .6)*z)@W@key.T)
                confidence=softmax(score/(t+1)**.5).max(2)
                if t==0:route=score.argmax(2)
                route=np.where(done,route,score.argmax(2));count+=~done
                done|=confidence>.95
                for method,path,reads in [('single',score.argmax(2),1)] if t==0 else ([('adaptive',route,count.mean()),('four',score.argmax(2),4)] if t==3 else []):
                    tag=phase+'/'+case+'/'+method
                    out[tag]=simulate(P,A,y,seen,path)
                    stats[tag]=[(path==np.arange(16)).mean(),float(reads)]
    return out,stats

def tune(P,A,W,Y,r,key):
    params=P+A+[W];mm=[0]*9;vv=[0]*9
    n=64;j=np.arange(n)
    for it in range(1,201):
        idx=r.integers(len(Y),size=n);y=Y[idx];unk=idx>=3200
        mask=r.random(y.shape).argsort(1)<10;m=np.zeros((n,24));path=[]
        views=r.integers(1,5)
        Q=(key+r.normal(0,.6/np.sqrt(views),key.shape))*np.sqrt(views)
        att=softmax(Q@W@key.T)
        for t in range(7):
            store=(2*y-1)*mask;obs=(store@att.T)*mask
            p,states=forward(P,obs)
            err=((p[:,:16]>.5)!=y)&~mask
            ok=~unk&~err.any(1)&~(((obs>0)!=y)&mask).any(1)
            d=p-np.column_stack([y,err,unk,ok])
            d[:,:16]*=~mask;d[:,16:32]*=~mask
            x=np.column_stack([states[-1],p[:,32:],mask.mean(1),np.ones(n)])
            m,val,c=step(x,m,A)
            path.append((store,obs,p,states,d,mask.copy(),val,c,ok))
            if t<6:mask[j,np.where(mask,-1,p[:,16:32]).argmax(1)]=True
        D=[np.zeros_like(a) for a in params];future=np.zeros(n);dh=0
        for t in reversed(range(7)):
            store,obs,p,(enc,gate,mem,H),d,mask,val,(f,old,a,u,h),ok=path[t]
            tar=np.column_stack([ok,unk,future-.06])
            future=tar[j,val[:,:2 if t==6 else 3].argmax(1)]
            e=(val-tar)/(7*n)
            D[7]+=np.column_stack([h,np.ones(n)]).T@e
            dh=dh+e@A[2][:-1].T
            du=dh*a*(1-u*u);dg=dh*(u-old)*a*(1-a)
            D[5]+=f.T@du;D[6]+=f.T@dg
            df=du@A[0].T+dg@A[1].T
            dh=dh*(1-a)+df[:,68:]
            d*=.25/(7*n);d[:,32:]+=df[:,64:66]*p[:,32:]*(1-p[:,32:])
            dH=(d@P[3].T+df[:,:64])*(1-H*H)
            dm=dH@P[1].T;dz=dm*enc*gate*(1-gate)
            de=dm*gate+dz@P[0].T
            da=((de[:,:16]+np.sign(obs)*de[:,16:]+(obs-store)/(7*n))*mask).T@store
            D[8]+=Q.T@(att*(da-(att*da).sum(1,keepdims=True)))@key
            for l,g in enumerate([enc.T@dz,mem.T@dH,dH.sum(0),H.T@d,d.sum(0)]):D[l]+=g
        for l,grad in enumerate(D):
            mm[l]=.9*mm[l]+.1*grad;vv[l]=.999*vv[l]+.001*grad**2
            params[l]-=(.003 if l==8 else .0004)*mm[l]/(1-.9**it)/(np.sqrt(vv[l]/(1-.999**it))+1e-8)
def softmax(z):
    a=np.exp(z-z.max(-1,keepdims=True));return a/a.sum(-1,keepdims=True)
def simulate(P,A,y,seen,route):
    mask=seen.copy();j=np.arange(len(y));m=np.zeros((len(j),24));out=np.zeros((len(j),4))
    store=np.where(seen,2*y-1,0).astype(np.int8)
    for t in range(7):
        obs=np.take_along_axis(store[j],route[j],1)*mask[j]
        p,(_,_,_,h)=forward(P,obs)
        q=np.where(mask[j],-1,p[:,16:32]).argmax(1)
        est=np.where(mask[j],obs>0,p[:,:16]>.5)
        x=np.column_stack([h,p[:,32:],mask[j].mean(1),np.ones(len(j))])
        m,v,_=step(x,m,A)
        act=v[:,:2 if t==6 else 3].argmax(1)
        reject=act==1;ok=(act==0)&(est==y[j]).all(1)&(j<1200)
        go=act==2
        out[j[~go]]=np.column_stack([ok,reject,np.full(len(j),t),ok+.25*reject-.06*t])[~go]
        j=j[go];m=m[go]
        if not len(j):break
        ids=q[go];assert not mask[j,ids].any()
        mask[j,ids]=True;store[j,ids]=2*y[j,ids]-1
    return [s.mean(0).tolist() for s in [out,out[:1200],out[1200:]]]
raw=[run(s) for s in range(5)]
avg,metrics=[{k:np.mean([r[i][k] for r in raw],0).tolist() for k in raw[0][i]} for i in range(2)]
for k,v in avg.items():print(k,np.round([v[1][0],v[1][1],v[2][1],v[0][2],*metrics.get(k,[])],5))
with open('native_cognition_187_results.json','w') as f:json.dump(dict(groups=['all','known','outside'],columns=['exact','reject','queries','utility_excluding_address_reads'],routing=['accuracy','views_per_address'],mean=avg,metrics=metrics,raw=raw),f,indent=2)
