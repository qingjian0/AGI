"""NumPy. Compare six policies on paired streams. No ground truth in fitting."""
import json
import numpy as np

def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)

def fit(A,B,mode):
    X=np.stack([A,B],1).reshape(-1,32)
    S=np.zeros_like(X)
    N=np.zeros(len(X))
    k=0
    prev=-1
    targets={}
    births=[]
    for i,x in enumerate(X):
        sim=unit(S[:k])@x
        j=int(sim.argmax()) if k else -1
        cut=.25 if mode.startswith('stress') else .55
        if k and mode=='variance' and N[j]>=3:
            cut=np.clip(np.linalg.norm(S[j])/N[j]-.22,.35,.70)
        if k and mode=='posterior':
            # Heuristic softmax over candidates and a new-cluster option.
            logits=16*(sim-.55)+.5*np.log(N[:k])
            j=int(logits.argmax())
            cut=-1 if logits[j]>=0 else 2
        if mode=='prediction' and i%2 and prev in targets:
            cut=.45 if j==targets[prev] else .65
        if not k or sim[j]<cut:
            j=k
            k+=1
        S[j]+=x
        N[j]+=1
        if i%2:
            targets[prev]=j
        prev=j
        if (i+1)%64==0:
            births.append(k)
    C=unit(S[:k])
    edits=0
    if mode in ('merge','split','stress_split'):
        # Offline consolidation uses the same buffered pairs each round.
        for _ in range(3):
            ids=(A@C.T).argmax(1)
            H=np.zeros_like(C)
            np.add.at(H,ids,B)
            if mode=='merge':
                score=np.triu((C@C.T>.36)&(unit(H)@unit(H).T>.42),1)
                keep=np.ones(len(C),bool)
                for u,v in zip(*np.where(score)):
                    if keep[u] and keep[v]:
                        C[u]=unit(C[u]+C[v])
                        keep[v]=False
                        edits+=1
                C=C[keep]
            else:
                add=[]
                for j in np.unique(ids):
                    ix=np.where(ids==j)[0]
                    if len(ix)<6 or np.linalg.norm(H[j])/len(ix)>.63:
                        continue
                    Z=B[ix]
                    l,r=np.unravel_index((Z@Z.T).argmin(),(len(ix),)*2)
                    grp=Z@(Z[l]-Z[r])>0
                    if min(grp.sum(),(~grp).sum())<2:
                        continue
                    a,b=unit(A[ix[grp]].sum(0)),unit(A[ix[~grp]].sum(0))
                    if a@b<.48:
                        C[j]=a
                        add.append(b)
                        edits+=1
                if add:
                    C=np.vstack([C,add])
    return C,births,edits

def trial(seed,noise):
    r=np.random.default_rng(seed)
    centers=unit(r.normal(size=(40,32)))
    order=r.permutation(32)
    nxt=np.empty(32,int)
    nxt[order]=np.roll(order,-1)
    ix=np.concatenate([r.permutation(32) for _ in range(8)])
    def obs(i):
        return unit(centers[i]+noise*r.normal(size=centers[i].shape))
    A,B=obs(ix),obs(nxt[ix])
    ids=np.repeat(np.arange(40),8)
    test=obs(ids)
    results={}
    for mode in ('fixed','variance','posterior','prediction','merge','split','stress','stress_split'):
        C,births,edits=fit(A,B,mode)
        # Shared recount after consolidation. No access to hidden labels.
        edges=[{} for _ in C]
        for i,j in zip((A@C.T).argmax(1),(B@C.T).argmax(1)):
            edges[i][j]=edges[i].get(j,0)+1
        step=np.array([max(e,key=e.get) if e else -1 for e in edges]+[-1])
        sim=test@C.T
        match=np.where(sim.max(1)>=.55,sim.argmax(1),-1)
        decode=(C@centers[:32].T).argmax(1)
        h=match[:256]
        truth=ids[:256]
        row=dict(count=len(C),edits=edits,unknown=float((match[256:]<0).mean()),
                 rejected=float((h<0).mean()),births=births,
                 prototype_bytes=C.nbytes,edges=sum(map(len,edges)))
        for k in range(9):
            if k in (0,1,8):
                row[str(k)]=float(((h>=0)&(decode[h]==truth)).mean())
            h=step[h]
            truth=nxt[truth]
        results[mode]=row
    return results

if __name__=='__main__':
    data={}
    for noise in (.08,.16,.24):
        runs=[trial(s,noise) for s in range(30)]
        means={m:{k:np.mean([r[m][k] for r in runs],axis=0).tolist()
                  for k in runs[0][m]} for m in runs[0]}
        data[str(noise)]=dict(means=means,runs=runs)
        for m,a in means.items():
            print(noise,m,*[round(a[k],4) for k in ('count','edits','0','8','unknown','rejected')])
    with open('native_cognition_151_results.json','w') as f:
        json.dump(data,f)
