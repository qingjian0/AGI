"""Run with python3 native_cognition_158.py. Only the evaluator sees truth."""
import numpy as np,json
N,B,T=32,1024,160
regimes=[('stable',0,.35),('fast',.4,.05),('normal',.08,.2)]
names=['last','confirm','vote','adaptive']
def simulate(seed):
    r=np.random.default_rng(seed)
    y=r.integers(N,size=B)
    truth=[]; obs=[]
    for _,p,e in regimes:
        for _ in range(T):
            y=(y+(r.random(B)<p)*r.integers(1,N,B))%N
            truth.append(y)
            obs.append((y+(r.random(B)<e)*r.integers(1,N,B))%N)
    return np.array(obs),np.array(truth)

def infer(x):
    # Each column has separate scores. No block boundaries or rates supplied.
    b=x.shape[1]; j=np.arange(b)
    count=np.zeros((b,N),int)
    score=np.zeros((3,b))
    confirmed=x[0].copy()
    out=[]; picks=[]
    for t,z in enumerate(x):
        if t:
            score=.92*score+(pred==z)
            confirmed=np.where(z==x[t-1],z,confirmed)
        if t>=8: count[j,x[t-8]]-=1
        count[j,z]+=1
        hist=x[max(0,t-7):t+1][::-1]
        vote=hist[count[j,hist].argmax(0),j]
        pred=np.stack([z,confirmed,vote])
        pick=score.argmax(0)
        picks.append(pick)
        out.append(np.vstack([pred,pred[pick,j]]))
    return np.array(out),np.array(picks)

def run(seed):
    x,y=simulate(seed)
    a,picks=infer(x)
    assert np.array_equal(infer(x[:173])[0],a[:173])
    d={}
    for i,(name,_,_) in enumerate(regimes):
        s=slice(i*T+1,(i+1)*T)
        prev=slice(i*T,(i+1)*T-1)
        d[name]=(a[s]==y[s,None,:]).mean((0,2)).tolist()
        d[name+'_picks']=[float((picks[s]==k).mean()) for k in range(3)]
        if i==0:
            mask=(x[s]!=y[s])[:,None,:] & (a[prev]==y[s,None,:])
            d['false_overwrite']=((mask & (a[s]!=y[s,None,:])).sum((0,2))/mask.sum((0,2))).tolist()
    # First correct estimate after a change, conditioned on 5 stable readings.
    idx=np.arange(T,2*T-4)
    changed=y[idx]!=y[idx-1]
    for k in range(1,5): changed &= y[idx+k]==y[idx]
    delay=np.full((len(idx),4,B),5)
    for k in range(5):
        delay=np.where((delay==5)&(a[idx+k]==y[idx,None,:]),k,delay)
    observed=delay.transpose(0,2,1)[changed]
    d['hit_within_two']=(observed<=1).mean(0).tolist()
    d['delay_capped5']=observed.mean(0).tolist()
    d['events']=len(observed)
    return d
if __name__=='__main__':
    rows=[run(s) for s in range(5)]
    avg={k:np.mean([r[k] for r in rows],axis=0).tolist() for k in rows[0]}
    # Identical evidence: 3 false readings or a genuine 3-step change.
    seq=np.array([0]*12+[1]*3+[0]*5)
    a,_=infer(seq[:,None])
    twin=a[12:15,:,0].T.tolist()
    print(avg,twin)
    with open('native_cognition_158_results.json','w') as f:
        json.dump(dict(seeds=list(range(5)),streams=B,block_length=T,regimes=regimes,
            methods=names,pick_order=names[:3],mean=avg,raw=rows,
            twin_input=seq.tolist(),twin_predictions_during_conflict=twin),f,indent=2)
