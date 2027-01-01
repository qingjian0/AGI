"""NumPy. One hidden trigger. Positive iff all trigger actions are on, before noise."""
import numpy as np
import itertools,json
N=500
def masks(k):
    return [sum(1<<j for j in s) for s in itertools.combinations(range(6),k)]
H=np.array(masks(2)+masks(3))
A=np.array(sum([masks(k) for k in range(2,6)],[]))
C=np.array([int(a).bit_count() for a in A])
F=((A[:,None]&H)==H).astype(float)
assert np.unique(F.T,axis=0).shape[0]==35
def run(seed):
    r=np.random.default_rng(seed)
    u=r.random((N,24))
    out={}
    for label,truth,nh in [('pair',r.integers(15,size=N),15),('missing',r.integers(15,35,size=N),15)]:
        for case,h in [(label,nh),('expanded_'+label,35)]:
            for mode in ['pair','random','design']:
                p=np.full((N,h),1/h)
                left=np.full(N,48);calls=np.zeros(N,int)
                for t in range(24):
                    j=np.flatnonzero(left>=2)
                    if not len(j): break
                    if mode=='pair': a=(p[j,:15]+r.random((len(j),15))*1e-12).argmax(1)
                    else:
                        if mode=='random': score=r.random((len(j),len(A)))
                        else:
                            q=.1+.8*(p[j]@F[:,:h].T)
                            score=(-q*np.log2(q)-(1-q)*np.log2(1-q)-.4689955935892812)/C
                        score[C[None,:]>left[j,None]]=-np.inf
                        a=score.argmax(1)
                    y=(F[a,truth[j]]>0)^(u[j,t]<.1)
                    p[j]*=np.where(F[a,:h]==y[:,None],.9,.1)
                    p[j]/=p[j].sum(1,keepdims=True)
                    left[j]-=C[a];calls[j]+=1
                assert left.min()>=0 and np.allclose(p.sum(1),1)
                ok=p.argmax(1)==truth
                out[case+'/'+mode]=[ok.mean(),((~ok)&(p.max(1)>=.95)).mean(),calls.mean(),48-left.mean()]
    return out
if __name__=='__main__':
    raw=[run(i) for i in range(5)]
    mean={k:np.mean([r[k] for r in raw],0).tolist() for k in raw[0]}
    for k,v in mean.items():print(k,np.round(v,4))
    with open('native_cognition_171_results.json','w') as f:
        json.dump(dict(columns=['exact','wrong_and_confident','queries','cost'],seeds=list(range(5)),mean=mean,raw=raw),f,indent=2)
