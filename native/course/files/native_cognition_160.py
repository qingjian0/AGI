"""Python + NumPy. Six causal policies, hidden truth only in simulator and scoring."""
import numpy as np,json
B=512
names=['fixed','history','vote','static_bayes','joint','audit']
def infer(x,dedup=False):
    n=x.shape[2]
    prior=np.full((3,n),.01) # probability of degraded primary
    agree=np.full(n,.725)
    identical=np.ones(n,bool)
    same=np.ones(n,bool); seen=np.zeros(n,int)
    out=[]; alarms=[]; cost=[]
    for t,(a,b,c) in enumerate(x):
        ref=np.where(identical & (t>=24) & dedup,b,b+c)
        identical &= b==c
        prior[1:]=.01+.98*prior[1:]
        check=(prior[2]>.1)|(t%4==0)
        audit_ref=np.where(same & (seen>=24) & dedup,b,b+c)
        same &= (~check)|(b==c)
        seen+=check
        # Prior reliability for current prediction. Integrate over two health states.
        r=np.vstack([np.full(n,.95),np.clip(2*agree-.5,.5,.99),
                     np.full(n,.75),.95-.35*prior])
        lo=np.log(r/(1-r))*a
        lo[1:]+=np.log(3)*ref
        lo[5]+=np.log(3)*(audit_ref-ref)
        lo[5,~check]=lo[0,~check]
        out.append(1/(1+np.exp(-lo)))
        cost.append(np.where(check,5,3))
        agree=.95*agree+.05*((a==b)*.5+(a==c)*.5)
        # P(world=a | b,c) under independent 75% references.
        s=1/(1+np.exp(-np.log(3)*a*ref))
        good=.05+.9*s
        bad=.4+.2*s
        post=prior*bad/(prior*bad+(1-prior)*good)
        sa=1/(1+np.exp(-np.log(3)*a*audit_ref))
        v=prior[2]*(.4+.2*sa)
        post[2]=v/(v+(1-prior[2])*(.05+.9*sa))
        post[2,~check]=prior[2,~check]
        prior=post
        alarms.append(np.vstack([np.zeros(n),2*agree-.5<.775,np.zeros(n),prior>.5]))
    return np.array(out),np.array(alarms,dtype=bool),np.array(cost)
def run(seed,shared,dedup):
    rng=np.random.default_rng(seed)
    y=rng.choice([-1,1],(400,B))
    p=np.repeat([.95,.6,.95],[100,200,100])
    x=np.where(rng.random((400,3,B))<np.column_stack([p,np.full((400,2),.75)])[:,:,None],1,-1)*y[:,None]
    if shared: x[:,2]=x[:,1]
    q,alarm,cost=infer(x,dedup)
    assert np.allclose(infer(x[:13],dedup)[0],q[:13])
    if not dedup: assert np.array_equal(q[:,2]>.5,x.sum(1)>0)
    d={}
    for tag,k in [('healthy',slice(100)),('fault',slice(100,300)),('recovery',slice(300,400))]:
        z=q[k]; truth=y[k,None]>0
        err=(z>.5)!=truth
        d[tag]=np.array([1-err.mean((0,2)),(err&(np.maximum(z,1-z)>=.94)).mean((0,2)),
           ((z-truth)**2).mean((0,2)),alarm[k].mean((0,2)),[3,5,5,5,5,cost[k].mean()]]).T.tolist()
    # First alert counting first faulty sample as 1. Misses assigned 201.
    f=alarm[100:300]
    d['delay']=np.where(f.any(0),f.argmax(0)+1,201).mean(1).tolist()
    d['miss']=(~f.any(0)).mean(1).tolist()
    return d
if __name__=='__main__':
    report=dict(methods=names,columns=['accuracy','confident_errors_all','brier','alert_fraction','cost'],seeds=list(range(5)),streams_per_seed=B)
    for case in ['independent','duplicate','duplicate_filter','independent_filter']:
        rows=[run(i,case.startswith("duplicate"),case.endswith("filter")) for i in range(5)]
        avg={k:np.mean([r[k] for r in rows],0).tolist() for k in rows[0]}
        report[case]=dict(raw=rows,mean=avg)
        print(case,np.round(avg['fault'],5),np.round(avg['delay'],2),avg['miss'])
        print(np.round(np.array(avg['healthy'])[:,3],4),np.round(np.array(avg['recovery'])[:,0],4))
    with open('native_cognition_160_results.json','w') as f: json.dump(report,f,indent=2)
