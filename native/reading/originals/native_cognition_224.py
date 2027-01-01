"""NumPy CPU. One-shot noisy key/value recall; all queries precede feedback."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,json
def episode(r,b,n,noise):
    identity=r.normal(size=(b,n,16))
    def view():
        return np.concatenate([(identity+noise*r.normal(size=identity.shape))/np.sqrt(1+noise**2),r.normal(size=(b,n,32))],2)
    k,q=view(),view()
    v=r.choice([-1,1],(b,n,8))
    order=r.random((b,n)).argsort(1)
    idx=np.arange(b)[:,None]
    return k,q[idx,order],v,order,v[idx,order]
def train(seed):
    r=np.random.default_rng(22400+seed)
    w=np.ones(48)*.25;m=s=0
    for i in range(1,401):
        k,q,_,o,_=episode(r,16,16,.6)
        z=(q*w)@k.transpose(0,2,1)
        p=np.exp(z-z.max(2,keepdims=True));p/=p.sum(2,keepdims=True)
        p[np.arange(16)[:,None],np.arange(16),o]-=1
        g=((p@k)*q).mean((0,1))
        m=.9*m+.1*g;s=.999*s+.001*g*g
        w-=.025*m/(1-.9**i)/(np.sqrt(s/(1-.999**i))+1e-8)
    return w
def score(v,t):
    ok=(v>=0)==(t>=0)
    return np.stack([ok.mean((1,2)),ok.all(2).mean(1)],1)
def test(W,n,noise):
    r=np.random.default_rng(224500+n)
    out={}
    for _ in range(16):
        k,q,v,o,t=episode(r,16,n,noise)
        b=np.arange(16)[:,None]
        # A random cycle leaves no value at its original address.
        perm=r.random((16,n)).argsort(1)
        ix=np.empty_like(perm);ix[b,perm]=np.roll(perm,1,1)
        alt=np.roll(v,1,axis=0)
        def add(name,pred):
            out.setdefault(name,[]).append(score(pred,t))
        def lookup(w,keys=k):return ((q*w)@keys.transpose(0,2,1)).argmax(2)
        add('raw',v[b,lookup(np.ones(48))])
        add('empty',np.zeros_like(t))
        add('address_only',np.ones_like(t))
        add('content_only',v.mean(1,keepdims=True))
        add('oracle',v[b,lookup(np.r_[np.ones(16),np.zeros(32)])])
        for i,w in enumerate(W):
            j=lookup(w)
            positive=w.clip(min=0);kw=k*positive
            sim=(q*positive)@k.transpose(0,2,1)
            cos=(sim/np.sqrt(np.maximum((kw*k).sum(2),1e-8))[:,None,:]).argmax(2)
            add("normalized"+str(i),v[b,cos])
            add("norm_shuffle"+str(i),v[b,ix[b,cos]])
            add("norm_swap"+str(i),alt[b,cos])
            out.setdefault("norm_hit"+str(i),[]).append((cos==o).mean(1))
            add('learned'+str(i),v[b,j])
            add('swapped'+str(i),alt[b,j])
            add('shuffled'+str(i),v[b,ix[b,j]])
            add('other_bank'+str(i),alt[b,lookup(w,np.roll(k,1,axis=0))])
            out.setdefault('hit'+str(i),[]).append((j==o).mean(1))
    return {k:np.concatenate(a).tolist() for k,a in out.items()}
W=np.stack([train(i) for i in range(3)])
print(W[:,:16].mean(),abs(W[:,16:]).mean())
data={}
for n,s in [(8,.6),(16,.6),(64,.6),(128,.6),(16,.2),(16,1.2)]:
    a=test(W,n,s);data[str((n,s))]=a
    print(n,s,[(k,np.round(np.mean([a[k+str(i)] for i in range(3)],axis=(0,1)),4)) for k in ['learned','hit']],np.round(np.mean(a['raw'],0),4))
    if n==16 and s==.6:
        for k,v in a.items():print(k,np.round(np.mean(v,0),4))
json.dump(dict(weights=W.tolist(),columns=['bit_accuracy','exact8'],hit='address accuracy',results=data),open('native_cognition_224_results.json','w'))
