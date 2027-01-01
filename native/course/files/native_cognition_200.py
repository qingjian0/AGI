"""Python 3 standard library. Byte program induction and macro transfer."""
import random,json,statistics,collections
ops=[lambda x:(2*x%256)+(x>>7),lambda x:x^1,lambda x:x^(x>>1),lambda x:((x&85)<<1)|((x&170)>>1)]
def table(p):
    a=bytes(range(256))
    for i in p:a=a.translate(base[i])
    return a
base=[bytes(map(f,range(256))) for f in ops]
atoms=[(i,) for i in range(4)]
def library(actions,limit):
    seen={table(()):0}
    paths=[(table(()),())]
    trans=[(p,table(p)) for p in actions]
    count=0
    for x,s in paths:
        for p,t in trans:
            count+=1
            y=x.translate(t)
            if y not in seen:
                seen[y]=count
                paths.append((y,s+p))
            if count==limit:return [(y,seen[y]) for y,s in paths],count
    return [(y,seen[y]) for y,s in paths],count
def makepool():
    paths={table(()):()}
    for depth in range(8):
        for y,p in list(paths.items()):
            if len(p)==depth:
                for i,t in enumerate(base):paths.setdefault(y.translate(t),p+(i,))
    return list(paths.items())
pool=makepool()
import numpy as np
Y=np.array([list(y) for y,p in pool],dtype=np.uint8)
depth=np.array([len(p) for y,p in pool])
B=2*np.unpackbits(np.arange(256,dtype=np.uint8)[:,None],axis=1).astype('f')-1
parity=(np.abs(B.sum(1)*0)+np.array([(-1)**i.bit_count() for i in range(256)])).astype('f')
masks=np.array([i for i in range(256) if i.bit_count()<=2])
L=parity[np.arange(256)[:,None]&masks]
def feature(ids,x):
    return ((L[x].transpose(0,2,1)@B[Y[ids[:,None],x]])/4).reshape(len(ids),-1)
def rand(r,n):return np.argpartition(r.random((n,256)),15,axis=1)[:,:16]
def design(r,n,blocked=None):
    # Greedy diversity: minimize accumulated squared correlations with earlier inputs.
    gram=(L@L.T)**2
    cost=np.zeros((n,256),'f');out=[]
    if blocked is not None:cost[np.arange(n)[:,None],blocked]=1e8
    for _ in range(16):
        a=(cost+r.random(cost.shape)*.1).argmin(1)
        out.append(a);cost+=gram[a];cost[np.arange(n),a]=1e8
    return np.array(out).T
def unit(x):
    d=np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-7)
    return x/d,d
def run(seed):
    r=np.random.default_rng(seed)
    train=np.where(depth<8)[0]
    w=r.normal(0,.06,(296,128)).astype('f');v=r.normal(0,.09,(128,64)).astype('f')
    init=[w.copy(),v.copy()]
    def enc(x,P):
        h=np.tanh(x@P[0]);z,d=unit(h@P[1]);return z,h,d
    m=[0,0];s=[0,0]
    for t in range(1,601):
        ids=r.choice(train,64,replace=False)
        x=feature(np.tile(ids,2),rand(r,128))
        z,h,d=enc(x,[w,v]);a,b=np.split(z,2)
        logits=a@b.T/.08
        p=np.exp(logits-logits.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
        p[np.diag_indices(64)]-=1
        dz=np.vstack([p@b,p.T@a])/(64*.08)
        du=(dz-z*(dz*z).sum(1,keepdims=True))/d
        grads=[x.T@((du@v.T)*(1-h*h)),h.T@du]
        for j,(param,g) in enumerate(zip([w,v],grads)):
            m[j]=.9*m[j]+.1*g;s[j]=.999*s[j]+.001*g*g
            param-=.002*m[j]/(1-.9**t)/(np.sqrt(s[j]/(1-.999**t))+1e-8)
    if seed==0:np.savez('native_cognition_200_seed0.npz',w=w,v=v,masks=masks)
    ids=r.choice(np.where(depth==8)[0],1024,replace=False)
    refs=rand(r,len(ids));gallery=feature(ids,refs)
    results={}
    queries=[('random',rand(r,len(ids))),('designed',design(r,len(ids)))]
    split=np.repeat(np.array([r.permutation(256) for _ in range(32)]),32,axis=0)
    rr=np.arange(len(ids))[:,None]
    def draw(offset):
        return split[rr,np.argpartition(r.random((len(ids),128)),15,axis=1)[:,:16]+offset]
    strict_refs=draw(0);strict=feature(ids,strict_refs)
    queries.extend([('disjoint',draw(128)),('disjoint_design',design(r,len(ids),split[:,:128]))])
    for name,q in queries:
        if name.startswith('disjoint'):
            assert not (q[:,:,None]==split[:,None,:128]).any()
            gallery=strict
        x=feature(ids,q)
        # With 16 known examples, test if their union with each gallery
        # is consistent with an affine map. Use only a unique signature per view.
        def signature(x):
            pool=parity[x[:,:,None]&np.arange(256)]
            votes=pool.transpose(0,2,1)@B[Y[ids[:,None],x]]
            ok=(abs(votes)==16)
            unique=(ok.sum(1)==1).all(1)
            signs=np.max(votes,axis=1)==16
            return np.c_[ok.argmax(1),signs],unique
        sig1,u=signature(q)
        sig2,vv=signature(strict_refs if name.startswith('disjoint') else refs)
        match=(sig1==sig2).all(1)&u&vv
        results['affine_'+name]=[float(match.mean()),float(u.mean()),float(vv.mean())]
        for mode,fn in [('fusion',lambda u:unit(np.c_[unit(u)[0],enc(u,[w,v])[0]])[0]),('raw',lambda u:unit(u)[0]),('initial',lambda u:enc(u,init)[0]),('trained',lambda u:enc(u,[w,v])[0])]:
            scores=(fn(x).reshape(32,32,-1)@fn(gallery).reshape(32,32,-1).transpose(0,2,1))
            pair=np.diagonal(scores,axis1=1,axis2=2)
            idx=np.arange(32)
            neg=np.where(np.eye(32,dtype=bool),-2,scores).max(2)
            results[mode+'_'+name]=[float((pair>neg).mean()),float(pair.mean()),float(neg.mean())]
    return results
raw=[run(i) for i in range(5)]
mean={k:np.mean([d[k] for d in raw],0).tolist() for k in raw[0]}
print(mean)
with open('native_cognition_200_results.json','w') as f:json.dump(dict(affine_columns=['both_unique_and_match','query_unique','reference_unique'],columns=['strict_top1','same_cos','hardest_other_cos'],mean=mean,raw=raw),f,indent=2)
