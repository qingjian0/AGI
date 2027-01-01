"""Python 3 + NumPy. Learn groups from unlabeled history. Truth for scoring only."""
import numpy as np,json
H,N=1024,10000
def groups(x):
    # Connected components of high pairwise agreement
    z=x.astype(float)
    adj=z.T@z/len(z)>.5
    left=set(range(x.shape[1])); out=[]
    while left:
        stack=[left.pop()]; g=[]
        while stack:
            i=stack.pop(); g.append(i)
            new=left.intersection(np.flatnonzero(adj[i]))
            left-=new; stack.extend(new)
        out.append(g)
    return out

def decide(history,x,coin,probe):
    gs=groups(history)
    def vote(score): return np.where(score==0,coin,np.sign(score))
    unique=np.unique(history,axis=1,return_index=True)[1]
    s=sum(np.sign(x[:,g].sum(1)) for g in gs)
    tie=s==0
    active=vote(s)
    if tie.any(): active[tie]=probe(tie)
    return [x.sum(1),x[:,unique].sum(1),s,active],tie,sorted(map(len,gs))

def run(seed,k,noise,qa,qb,verify):
    r=np.random.default_rng(seed)
    m=H+N
    y=r.choice([-1,1],m)
    def sensor(q): return y*np.where(r.random(m)<q,1,-1)
    a=sensor(qa)
    copies=a[:,None]*np.where(r.random((m,k))<noise,-1,1)
    others=np.stack([sensor(qb) for _ in range(100-k)],1)
    x=np.column_stack([copies,others])[:,r.permutation(100)]
    v=sensor(verify)[H:]
    coin=r.choice([-1,1],N)
    scores,tie,sizes=decide(x[:H],x[H:],coin,lambda mask:v[mask])
    random_check=r.permutation(tie)
    scores.append(np.where(random_check,v,scores[0]))
    truth=y[H:]
    minority=(a[H:]!=truth)&(others[H:,0]==truth)
    assert sizes==[1]*(100-k)+[k],sizes
    if k==99: assert np.array_equal(tie,a[H:]!=others[H:,0])
    rows=[]
    for s in scores:
        pred=np.where(s==0,coin,np.sign(s))
        ok=pred==truth
        rows.append([ok.mean(),ok[minority].mean(),(s==0).mean()])
    return dict(sizes=sizes,metrics=rows,query_rate=tie.mean(),minority_n=int(minority.sum()),
                group_accuracy_when_decided=(np.sign(scores[2][~tie])==truth[~tie]).mean())
if __name__=='__main__':
    result=dict(seeds=list(range(5)),history=H,test=N,methods=['majority','exact','group','active','random_probe_majority'],
                metrics=['accuracy','accuracy_root_wrong_first_independent_correct','tie_rate'])
    for name,args in dict(exact=[99,0,.8,.8,.95],noisy=[99,.1,.8,.8,.95],
                          reverse=[99,.1,.8,.6,.95],weak_root=[99,.1,.6,.8,.95],
                          four_independent=[96,.1,.8,.8,.95],bad_probe=[99,.1,.8,.8,.55]).items():
        rows=[run(i,*args) for i in range(5)]
        avg={k:np.mean([row[k] for row in rows],axis=0).tolist() for k in ['metrics','query_rate','group_accuracy_when_decided']}
        result[name]=dict(parameters=dict(zip(['copies','flip','root','other','probe'],args)),mean=avg,raw=rows)
        print(name,np.round(avg['metrics'],5),avg['query_rate'],avg['group_accuracy_when_decided'])
    with open('native_cognition_161_results.json','w') as f: json.dump(result,f,indent=2)
