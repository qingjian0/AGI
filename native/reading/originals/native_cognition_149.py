"""CPU, NumPy. Paired trials using lesson 148's graph and write order."""
import json
import numpy as np

def trial(seed,d):
    r=np.random.default_rng(seed)
    order=r.permutation(32)
    y=np.empty(32,int)
    y[order]=np.roll(order,-1)
    seq=r.permutation(32)
    X=r.normal(size=(d,32))
    X/=np.linalg.norm(X,axis=0)
    out={}
    for mode in ('scalar','diagonal','matrix','protected','ridge'):
        W=np.zeros((d,d))
        P=np.eye(d)
        for i in seq:
            a,b=X[:,i],X[:,y[i]]
            e=b-W@a
            if mode=='scalar':
                W+=np.eye(d)*(e@a)
            elif mode=='diagonal':
                W+=np.diag(e*a)
            else:
                z=P@a
                denom=z@a+int(mode=='ridge')
                if denom<1e-10:
                    continue
                W+=np.outer(e,z)/denom
                if mode!='matrix':
                    P-=np.outer(z,z)/denom
        for snap in (False,True):
            h=X.copy()
            truth=np.arange(32)
            scores=[]
            for k in range(1,9):
                h=W@h
                pred=(X.T@h).argmax(0)
                truth=y[truth]
                if k in (1,2,4,8):
                    scores.append(float(np.mean(pred==truth)))
                if snap:
                    h=X[:,pred]
            out[mode+('_snap' if snap else '')]=scores
            if snap:
                assert scores[0]==out[mode][0]
    return out

if __name__=='__main__':
    report={'steps':[1,2,4,8],'seeds':list(range(100)),'runs':{},'means':{}}
    for d in (16,32,64):
        runs=[trial(s,d) for s in range(100)]
        means={m:np.mean([a[m] for a in runs],axis=0).tolist() for m in runs[0]}
        report['runs'][d]=runs
        report['means'][d]=means
        print(d,{m:np.round(v,5).tolist() for m,v in means.items()})
    with open('native_cognition_149_results.json','w') as f:
        json.dump(report,f)
