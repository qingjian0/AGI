"""CPU NumPy. Run beside native_cognition_271_290.py (real sequence test only)."""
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
def params(seed):
    r=np.random.default_rng(seed)
    return [r.normal(0,.48,(6,48)),r.normal(0,.35,48),np.array(.65)]
def encode(x,P):
    return np.tanh(x@P[0]+P[1])/np.sqrt(48)
def loss(P,r,n=32):
    y=tasks(r,n,'train');idx=r.random(y.shape).argsort(1)
    x=grid[idx];y=np.take_along_axis(y,idx,1)
    h=encode(x,P);w=np.zeros((n,48));cache=[]
    for j in range(32):
        z=h[:,j];e=y[:,j]-(w*z).sum(1)
        cache.append((w,e));w=w+P[2]*e[:,None]*z
    q=h[:,32:];err=(q*w[:,None,:]).sum(2)-y[:,32:]
    d=err/err.size
    dh=np.zeros_like(h);dh[:,32:]=d[:,:,None]*w[:,None,:]
    g=(d[:,:,None]*q).sum(1);da=0.
    for j in reversed(range(32)):
        z=h[:,j];old,e=cache[j];t=(g*z).sum(1)
        da+=t@e
        dh[:,j]=P[2]*(g*e[:,None]-t[:,None]*old)
        g=g-P[2]*t[:,None]*z
    u=dh*(1-48*h*h)/np.sqrt(48)
    return .5*(err**2).mean(),[x.reshape(-1,6).T@u.reshape(-1,48),u.sum((0,1)),da]
def train(s):
    P=params(s);r=np.random.default_rng(500+s)
    m=[0]*3;v=[0]*3;log=[]
    def val():return loss(P,np.random.default_rng(810),128)[0]
    log.append(val())
    check=[]
    for j,w in enumerate(P):
        direction=r.normal(size=w.shape);eps=1e-5
        d=loss(P,np.random.default_rng(810),128)[1][j]
        w+=eps*direction;hi=val();w-=2*eps*direction;lo=val();w+=eps*direction
        check.append(abs((hi-lo)/(2*eps)-(direction*d).sum()))
    assert max(check)<1e-6
    for it in range(1,801):
        _,grads=loss(P,r)
        for j,g in enumerate(grads):
            m[j]=.9*m[j]+.1*g;v[j]=.999*v[j]+.001*g*g
            P[j]-=.008*m[j]/(1-.9**it)/(np.sqrt(v[j]/(1-.999**it))+1e-8)
        P[2][...]=np.clip(P[2],.01,1.9)
        if it%200==0:log.append(val())
    return P,dict(val=log,gradient_error=max(check),alpha=float(P[2]))
def evaluate(P,kind,method):
    r=np.random.default_rng(115);n=256
    y=tasks(r, n,'maj' if kind=='switch' else kind)
    idx=r.random(y.shape).argsort(1);i=np.arange(n)
    w=np.zeros((n,48));h=encode(grid,P);curve=[]
    for j in range(32):
        if j==16 and kind=='switch':y=tasks(r,n,'mix')
        z=h[idx[:,j]];label=y[i,idx[:,j]]
        if method=='reset':w.fill(0)
        if method=='shuffle':label=np.roll(label,1)
        w+=P[2]*(label-(w*z).sum(1))[:,None]*z
        pred=w@h.T>=0
        correct=pred==(y>0)
        curve.append(np.take_along_axis(correct,idx[:,32:],1).mean())
    return dict(heldout=curve[-1],curve=curve,exact=correct.all(1).mean(),
                balanced=.5*sum(((pred==v)&((y>0)==v)).sum()/((y>0)==v).sum() for v in [False,True]))
def sequence(P):
    buf=np.frombuffer(pathlib.Path('native_cognition_271_290.py').read_bytes(),np.uint8)
    win=np.lib.stride_tricks.sliding_window_view(buf,7)
    h=encode(win[:,:6]/64.-1,P)
    y=2.*(((win[:,6]>=65)&(win[:,6]<=90))|((win[:,6]>=97)&(win[:,6]<=122)))-1
    split=int(.6*len(y));w=np.zeros(48);pred=[]
    for t,z in enumerate(h):
        pred.append(w@z>=0)
        w+=P[2]*(y[t]-w@z)*z
    def score(p):return np.mean(np.array(p)[split:]==(y[split:]>0))
    counts={};ctx=[]
    for t,row in enumerate(win):
        estimates=.5
        for j in [1,2,3]:
            key=bytes(row[6-j:6]);pos,total=counts.get(key,(0,0))
            estimates=(pos+4*estimates)/(total+4)
            counts[key]=(pos+int(y[t]>0),total+1)
        ctx.append(estimates>.5)
    return dict(byte_context=score(ctx),online=score(pred),majority=score(np.full(len(y),y[:split].mean()>0)),copy=score(np.roll(y,1)>0),test=len(y)-split)
def grow(kind,models):
    # Randomly propose products of raw coordinates, no target identities.
    # Fit on 24 points, choose prefix on 8, refit on all 32.
    r=np.random.default_rng(115);n=256
    y=tasks(r,n,'maj' if kind=='switch' else kind)
    idx=r.random(y.shape).argsort(1)
    if kind=='switch':
        old=y;y=tasks(r,n,'mix')
    rng=np.random.default_rng(314)
    out=[]
    for i in range(n):
        a=idx[i,:32];test=idx[i,32:]
        labels=y[i,a].copy()
        if kind=='switch':labels[:16]=old[i,a[:16]]
        X=np.c_[np.ones(64),grid]
        for j in range(32):
            d=int(rng.integers(2,5));z=grid[:,rng.choice(6,d,replace=False)].prod(1)
            if not (X==z[:,None]).all(0).any():X=np.c_[X,z]
        def fit(cols,m):
            Z=X[a[:m]][:,cols]
            return X[:,cols]@np.linalg.solve(Z.T@Z+.01*np.eye(len(cols)),Z.T@labels[:m])
        def select(m,limit):
            order=[];pred=np.zeros(64);err=[]
            for _ in range(limit):
                corr=abs(X[a[:m]].T@(labels[:m]-pred[a[:m]]))
                corr[order]=-1
                order.append(int(corr.argmax()))
                pred=fit(order,m)
                if m==24:err.append(((pred[a[24:]]-labels[24:])**2).mean()+.01*len(order))
            return pred,err,order
        _,err,_=select(24,7)
        length=1+int(np.argmin(err))
        pred,_,cols=select(32,length)
        full,_,_=select(32,7)
        hybrid=[]
        for W in models:
            H=encode(grid,W);state=np.zeros(48)
            for j,l in enumerate(a):
                state+=W[2]*(labels[j]-H[l]@state)*H[l]
                if j==23:valid=H[a[24:]]@state
            choose=np.mean((valid-labels[24:])**2)<min(err)
            guess=H@state if choose else pred
            hybrid.append(((guess[test]>0)==(y[i,test]>0)).mean())
        out.append([((pred[test]>0)==(y[i,test]>0)).mean(),float(((pred>0)==(y[i]>0)).all()),length,((full[test]>0)==(y[i,test]>0)).mean(),np.mean(hybrid)])
    return dict(columns=['heldout','exact','terms','unpruned','hybrid'],means=np.mean(out,0).tolist(),rows=out)

def main():
    weights={};report={}
    for s in range(3):
        P,log=train(s);print(s,log,flush=True)
        for j,p in enumerate(P):weights[f'p{s}_{j}']=p
        row=report[str(s)]=dict(training=log,sequence=sequence(P),before_sequence=sequence(params(s)))
        for kind in ['train','maj','xor','and','mix','switch']:
            row[kind]={m:evaluate(params(s) if m=='before' else P,kind,m) for m in ['before','learned','reset','shuffle']}
    models=[[weights[f'p{s}_{j}'] for j in range(3)] for s in range(3)]
    report['growth']={k:grow(k,models) for k in ['train','maj','xor','and','mix','switch']}
    np.savez('native_cognition_291_310_weights.npz',**weights)
    with open('native_cognition_291_310_results.json','w') as f:json.dump(report,f)
if __name__=='__main__':main()
