"""Nonempty AND triggers. Each trial disables one switch; a negative suggests membership."""
import numpy as np,json
def run(seed,n,k,e,b,rule="AND"):
    r=np.random.default_rng(seed);m=500
    truth=r.random((m,n)).argsort(1).argsort(1)<k
    flips=r.random((b//(n-1),m))<e
    rows=np.arange(m);out={}
    for mode in ('round','active','capped','known'):
        trials=np.zeros((m,n));neg=trials.copy()
        peak=np.ones(m);removed=np.zeros(m)
        # Uniformly selected initial singleton, then add/drop switches by evidence.
        order=np.random.default_rng(seed+500).random((m,n))
        prev=order==order.max(1,keepdims=True)
        for t,f in enumerate(flips):
            margin=2*neg-trials
            j=np.full(m,t%n) if mode=='round' else (abs(margin)+.01*trials-.001*order).argmin(1)
            z=(truth[rows,j] if rule=="AND" else np.zeros(m,bool))^f
            trials[rows,j]+=1;neg[rows,j]+=z
            # Beta(1,4) smoothed minority count; early estimates may be biased.
            noise=np.minimum(.49,(1+np.minimum(neg,trials-neg).sum(1))/(5+t+1))
            if mode=='known':noise=np.full(m,e)
            score=(2*neg-trials)*np.log((1-noise)/noise)[:,None]+1e-6*order
            pred=score>1e-5
            pred[rows,score.argmax(1)]=True
            if mode=='capped':pred &= score.argsort(1).argsort(1)>=n-3
            removed+=(prev&~pred).sum(1)
            peak=np.maximum(peak,pred.sum(1));prev=pred
        out[mode]=[(pred==truth).all(1).mean(),noise.mean(),peak.mean(),removed.mean()]
        if mode=='known':assert np.array_equal(pred,active)
        if mode=='active':active=pred.copy()
    return out
if __name__=='__main__':
    report={}
    for n,k,e,b,*rule in [(6,4,.1,96),(6,4,.1,192),(6,4,.2,192),(6,5,.1,192),(6,2,.1,192),(10,7,.1,540),(6,4,.1,192,"OR")]:
        raw=[run(s,n,k,e,b,*rule) for s in range(5)]
        avg={a:np.mean([v[a] for v in raw],0).tolist() for a in raw[0]}
        report[str((n,k,e,b,*rule))]=dict(mean=avg,raw=raw)
        print(n,k,e,b,np.round([avg[a][0] for a in avg],4),np.round(avg['active'],4))
    with open('native_cognition_173_results.json','w') as f:json.dump(dict(columns=['exact','noise_estimate','peak_size','removals'],seeds=list(range(5)),cases=report),f,indent=2)
