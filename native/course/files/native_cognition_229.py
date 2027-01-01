"""NumPy CPU. Row convention B[i,j]: i -> j. All thresholds fixed."""
import os,json,itertools
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
n=8;I=np.eye(n);pairs=list(itertools.combinations(range(n),2))
def prune(M,threshold=.3):
    # Greedy cycle prevention by descending absolute weight.
    B=np.zeros_like(M);reach=I.astype(bool)
    for k in np.argsort(-np.abs(M).ravel()):
        i,j=divmod(k,n)
        if abs(M[i,j])<threshold:break
        if not reach[j,i]:
            B[i,j]=M[i,j]
            reach|=reach[:,i,None]&reach[None,j,:]
    return B
def roll(B):
    # Held-out simultaneous interventions. Clamp both targets throughout.
    h=np.zeros((len(pairs),n));mask=np.ones_like(h)
    for row,(i,j) in enumerate(pairs):
        h[row,i]=2;h[row,j]=-2;mask[row,[i,j]]=0
    z=h.copy()
    for _ in range(n):z=h+mask*(z@B)
    assert np.allclose(z,h+mask*(z@B))
    return z[mask>0]
def trial(seed,weak=False):
    r=np.random.default_rng(seed)
    order=r.permutation(n)
    B=np.triu((r.random((n,n))<.31)*r.choice([-1,1],(n,n))*r.uniform(.1 if weak else .5,.95,(n,n)),1)
    B=B[order][:,order]
    T=np.linalg.inv(I-B)
    truth=roll(B)
    reach=np.linalg.inv(I-np.abs(B))>1e-8
    indirect=reach&(B==0)&(I==0)
    def score(M):
        a=M!=0;b=B!=0
        tp=int((a&b).sum());fp=int((a&~b).sum());fn=int((~a&b).sum())
        return [tp,fp,fn,int((a&indirect).sum()),int(indirect.sum()),int(np.array_equal(a,b)),float(np.mean((roll(M)-truth)**2)**.5)]
    # Each block uses 4 independent +3 and 4 independent -3 trials.
    bank=[]
    for i in range(n):
        E=r.normal(size=(10,8,n));E[:,:,i]=np.array([3,-3]*4)
        Y=E@np.linalg.inv(I-B*(1-I[i]))
        bank.append((Y[:,::2].mean(1)-Y[:,1::2].mean(1))/6)
    bank=np.array(bank)
    def recover(count):
        M=np.array([bank[i,:c].mean(0) for i,c in enumerate(count)])
        return M,I-np.linalg.inv(M)
    out={}
    for mode in ['balanced','random','adaptive']:
        count=np.ones(n,int)
        for j in range(9):
            M,D=recover(count)
            if j==0 and mode=='balanced':out['initial']=score(prune(D))
            if j==8:break
            if mode=='balanced':i=j
            if mode=='random':i=r.integers(n)
            if mode=='adaptive':
                uncertainty=np.exp(-((abs(D)-.3)/.18)**2)*(1-I)
                i=np.argmax(uncertainty.sum(1)/(count*(count+1)))
            count[i]+=1
        out[mode]=score(prune(D))
        if mode=='balanced':
            for cut in [.15,.3,.45]:
                G=prune(D,cut)
                out[str(cut)]=score(G)
                for j in range(n):
                    pa=np.flatnonzero(G[:,j])
                    if len(pa):G[pa,j]=np.linalg.lstsq(M[:,pa],(M-I)[:,j],rcond=None)[0]
                out["refit"+str(cut)]=score(G)
            if weak:break
            out['total_as_direct']=score(prune(M-I))
            out['zero']=score(np.zeros_like(B))
            assert np.allclose(I-np.linalg.inv(T),B)
            if seed==22900:out['example']=[B.tolist(),M.tolist(),prune(D).tolist()]
    return out
runs=[trial(i+22900) for i in range(500)]
mean={}
for k in runs[1]:
    a=np.array([o[k] for o in runs])
    tp,fp,fn,wrong,total=a[:,:5].sum(0)
    mean[k]=[tp/(tp+fp) if tp+fp else None,tp/(tp+fn),2*tp/(2*tp+fp+fn),wrong/total,*a[:,5:].mean(0)]
    print(k,mean[k])
for k in ['initial','random','adaptive','total_as_direct']:
    d=np.array([o[k][-1]-o['balanced'][-1] for o in runs])
    print(k,np.quantile(np.random.default_rng(229).choice(d,(3000,len(d))).mean(1),[.025,.975]))
weak=[trial(i+23900,True) for i in range(500)]
stress={}
for k in weak[0]:
    a=np.array([o[k] for o in weak])
    tp,fp,fn,wrong,total=a[:,:5].sum(0)
    stress[k]=[tp/(tp+fp),tp/(tp+fn),2*tp/(2*tp+fp+fn),wrong/total,*a[:,5:].mean(0)]
    print('stress',k,np.round(stress[k],4))
json.dump(dict(stress=stress,weak_runs=weak,summary_columns=['precision','recall','F1','indirect_false_rate','exact','joint_do_rmse'],raw_columns=['tp','fp','fn','indirect_false','indirect_total','exact','joint_do_rmse'],mean=mean,runs=runs),open('native_cognition_229_results.json','w'))
