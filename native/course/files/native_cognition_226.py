"""CPU NumPy. 128 keys, 16 known + 16 novel queries per independent bank.
Train/calibration/test banks disjoint. Strict identity, no accidental payload hits."""
import os,json
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
W=np.array(json.load(open('native_cognition_224_results.json'))['weights']).mean(0).clip(0)**.5
# First view: same observation law as 225. Other views: binary probes.
methods=['repeat','random','fixed','info','challenge','cost']
def entropy(p):
    p=np.clip(p,1e-10,1-1e-10)
    return -p*np.log2(p)-(1-p)*np.log2(1-p)
def simulate(seed,copy):
    r=np.random.default_rng(seed)
    n=64;N=n*32;idx=np.arange(N);bank=idx//32;target=idx%32;known=target<16
    def view(z):
        return np.concatenate([(z+.6*r.normal(size=z.shape))/np.sqrt(1.36),r.normal(size=(*z.shape[:2],32))],-1)
    def unit(z):
        z=z*W
        return z/np.linalg.norm(z,axis=-1,keepdims=True)
    ids=r.normal(size=(n,128,16));keys=unit(view(ids))
    q=ids[:,:32].copy();q[:,16:]=.85*q[:,16:]+np.sqrt(1-.85**2)*r.normal(size=(n,16,16))
    total=0
    for j in range(4):
        total=total+view(q)
        sim=(unit(total)@keys.transpose(0,2,1)).reshape(N,128)
        if j==0:first=sim
        if j==1:second=sim
    ranks=np.argsort(-first,axis=1)[:,:8]
    scores=first[idx[:,None],ranks]
    # Split mass between eight known hypotheses and one unknown.
    z=22*(scores-.72)
    prior=np.exp(z);prior/=prior.sum(1,keepdims=True)+1
    bits=r.integers(2,size=(n,128,24))
    true=bits[bank,target]
    latent=np.where(known[:,None]|(r.random(true.shape)<copy),true,r.integers(2,size=true.shape))
    cost=np.repeat([1,2],12)
    err=np.repeat([.13,.025],12)
    y=latent^(r.random(latent.shape)<err)
    like=err+(1-2*err)*bits[bank[:,None],ranks]
    like=np.concatenate([like,np.full((N,1,24),.5)],axis=1)
    random=r.random((N,24))
    def pack(score,pick,spent):
        return np.stack([score,known,known&(pick==target),spent],1)
    out={'repeat':pack(sim.max(1),sim.argmax(1),np.full(N,3))}
    for m in methods[1:]:
        p=np.c_[prior,1-prior.sum(1)]
        used=np.zeros((N,24),bool);left=np.full(N,3)
        for step in range(3):
            ok=(cost<=left[:,None])&~used
            mean=(p[:,None,:]@like)[:,0,:]
            if m=='fixed':v=np.broadcast_to(-np.arange(24),ok.shape)
            elif m=='random':v=random
            elif m=='challenge':
                top=p[:,:8].argmax(1);a=p[idx,top,None];b=like[idx,top]
                v=entropy(mean)-a*entropy(b)-(1-a)*entropy((mean-a*b)/(1-a))
            else:
                v=entropy(mean)-(1-p[:,8,None])*entropy(err)-p[:,8,None]
                if m=='cost':v/=cost
            k=np.where(ok,v,-np.inf).argmax(1)
            active=left>0
            l=like[idx,:,k]
            p*=np.where(active[:,None],np.where(y[idx,k,None],l,1-l),1.)
            p/=p.sum(1,keepdims=True)
            left-=active*cost[k];used[idx,k]=True
        out[m]=pack(p[:,:8].max(1),ranks[idx,p[:,:8].argmax(1)],3-left)
    def hybrid(view,num):
        top=np.argsort(-view,axis=1)[:,:8]
        weight=np.exp(22*(view[idx[:,None],top]-.72))
        match=bits[bank[:,None],top,:num]==y[:,None,:num]
        weight*=np.prod(np.where(match,1-err[:num],err[:num])/.5,2)
        return pack(weight.max(1)/(1+weight.sum(1)),top[idx,weight.argmax(1)],np.full(N,3))
    out['hybrid']=hybrid(second,2)
    return out
def batch(start,count,c):
    a=[simulate(start+i,c) for i in range(count)]
    return {m:np.vstack([v[m] for v in a]) for m in methods+['hybrid']}
def calibrate(d):
    return {m:np.quantile(v[v[:,1]==0,0],.95,method='higher') for m,v in d.items()}
def test(d,cuts):
    out={}
    for m,v in d.items():
        accept=v[:,0]>cuts[m];known=v[:,1]>0;hit=accept&(v[:,2]>0)
        out[m]=[accept[~known].mean(),hit[known].mean(),accept.mean(),hit.sum()/max(1,accept.sum()),v[:,3].mean()]
        print(m,np.round(out[m],4))
    return out
if __name__=='__main__':
    cuts=calibrate(batch(22600,4,0))
    report=dict(columns=['false_accept','known_correct','coverage','precision','extra_cost'],thresholds=cuts)
    for c in [0,.8,1]:
        report[str(c)]=test(batch(22700,8,c),cuts)
    strict=calibrate(batch(22610,4,.8))
    report['strict']=strict;report['recalibrated']=test(batch(22800,8,.8),strict)
    json.dump(report,open('native_cognition_226_results.json','w'),indent=2)
