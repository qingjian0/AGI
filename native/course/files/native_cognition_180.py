"""Reproduce lesson 179 and add a cache-aware rule. NumPy."""
import random,json,statistics,time
from collections import Counter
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
def paths(r,targets,cache):
    states=[];correct=[]
    for y in targets:
        mask=sum(1<<int(j) for j in r.choice(16,10,replace=False))
        idx=np.flatnonzero(((Z^y)&mask)==0)
        s=[];a=[]
        for t in range(7):
            c=idx[cache[idx]]
            hit=len(c)>0
            best=c[0] if hit else idx[0] if len(idx) else -1
            a.append(best>=0 and Z[best]==y)
            s.append([1,len(idx)==0,len(idx)==1,len(idx)==2,np.log1p(len(idx)),hit,len(c)>1,hit and len(idx)>1])
            if t==6:break
            unc=abs(T[idx].mean(0)-.5) if len(idx) else np.zeros(16)
            unc[(mask>>np.arange(16))%2==1]=2
            j=unc.argmin();mask|=1<<j
            idx=idx[T[idx,j]==((y>>j)&1)]
        states.append(s);correct.append(a)
    return np.array(states,float),np.array(correct)
def run(seed):
    r=np.random.default_rng(seed);ids=r.permutation(len(Z))
    cache=np.zeros(len(Z),bool);cache[ids[:32]]=True
    unknown=r.permutation(np.setdiff1d(np.arange(65536),Z))
    def batch(n,pool,u):
        return paths(r,np.r_[r.choice(Z[cache],2*n),r.choice(Z[pool],2*n),u[:n]],cache)
    x,y=batch(600,ids[32:1096],unknown[:600])
    z,h=batch(300,ids[1096:],unknown[600:])
    weights={};future=np.zeros(len(x))
    for t in range(6,-1,-1):
        f=x[:,t];targets=np.c_[y[:,t],np.full(len(x),.25),future-.06]
        w=np.linalg.solve(f.T@f+np.eye(8)*.1,f.T@targets)
        weights[t]=w
        a=(f@w)[:,:3 if t<6 else 2].argmax(1)
        future=targets[np.arange(len(x)),a]
    out={}
    for policy in ['fixed0','fixed1','fixed2','fixed3','fixed4','fixed5','fixed6','unique','cache_rule','learned']:
        stop=np.full(len(z),-1);reject=np.zeros(len(z),bool)
        for t in range(7):
            f=z[:,t]
            if policy=='learned':a=(f@weights[t])[:,:3 if t<6 else 2].argmax(1)
            elif policy=='cache_rule':a=np.where(f[:,1]>0,1,np.where((f[:,5]>0)|(f[:,2]>0)|(t==6),0,2))
            else:
                done=(f[:,2]>0) if policy=='unique' else t>=int(policy[-1])
                a=np.where(f[:,1]>0,1,np.where(done|(t==6),0,2))
            take=(stop<0)&(a!=2);stop[take]=t;reject[take]=a[take]==1
        assert min(stop)>=0
        ok=h[np.arange(len(z)),stop]&~reject
        stats=np.c_[ok,reject,stop,ok+.25*reject-.06*stop]
        out[policy]=[s.mean(0).tolist() for s in [stats,stats[:600],stats[600:1200],stats[1200:]]]
    return out
raw=[run(i) for i in range(5)]
avg={k:np.mean([r[k] for r in raw],0).tolist() for k in raw[0]}
import pathlib
old=pathlib.Path('native_cognition_179_results.json')
match=None
if old.exists():
    ref=json.loads(old.read_text())['raw']
    match=all(np.allclose(row[k],ref[i][k],atol=1e-12,rtol=0) for i,row in enumerate(raw) for k in ref[i])
for k in ['learned','cache_rule','unique','fixed6']:
    print(k,np.round(avg[k],5))
stress={}
for q in [.2,.5,.8]:
    w=np.array([(1-q)/2,(1-q)/2,q])
    stress[q]={k:float(w@np.array(v)[1:,3]) for k,v in avg.items()}
    print(q,max(stress[q],key=stress[q].get),[round(stress[q][k],4) for k in ['learned','cache_rule','fixed6']])
print(match, [round(r['learned'][0][3]-r['cache_rule'][0][3],5) for r in raw])
with open('native_cognition_180_results.json','w') as f:
    json.dump(dict(matches179=match,columns=['exact','reject','queries','utility'],groups=['mixed','cached','new','unknown'],mean=avg,reweighted=stress,raw=raw),f,indent=2)
