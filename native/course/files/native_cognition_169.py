"""Learn transition dynamics from single actions; evaluate unseen combinations."""
import numpy as np,json
def run(seed):
    r=np.random.default_rng(seed);d=8;k=4
    W=r.normal(0,.5,(k,d,d));base=.8*np.eye(d)+r.normal(0,.03,(d,d))
    def features(s,a):
        return np.concatenate([s]+[s*a[:,i,None] for i in range(k)],1)
    def sample(n,combo):
        s=r.normal(size=(n,d))
        if combo=='single': a=np.eye(k)[r.integers(k,size=n)]
        else:
            a=np.zeros((n,k))
            for row in a: row[r.choice(k,2,replace=False)]=1
        y=s@base+sum((s@W[i])*a[:,i,None] for i in range(k))
        return s,a,y
    s,a,y=sample(4096,'single')
    # Include no-op examples to identify base separately from single actions.
    z=r.normal(size=(1024,d));az=np.zeros((len(z),k))
    s=np.vstack([s,z]);a=np.vstack([a,az]);y=np.vstack([y,z@base])
    coef=np.linalg.lstsq(features(s,a),y,rcond=None)[0]
    out={}
    for case in ['single','pair']:
        s,a,y=sample(4096,case)
        pred=features(s,a)@coef
        additive=pred.copy()
        # Naive reuse of a single-action transition for multi-action input.
        first=np.eye(k)[a.argmax(1)]
        naive=features(s,first)@coef
        out[case]=[np.mean((pred-y)**2),np.mean((naive-y)**2)]
        # A hidden interaction absent from all training examples.
        nonlinear=y+(a[:,0]*a[:,1])[:,None]*s
        out[case+'_interaction']=[np.mean((additive-nonlinear)**2)]
    return out
if __name__=='__main__':
    rows=[run(i) for i in range(5)]
    mean={k:np.mean([r[k] for r in rows],0).tolist() for k in rows[0]}
    print(mean)
    with open('native_cognition_169_results.json','w') as f:json.dump(dict(mean=mean,raw=rows,columns=['composed_mse','first_action_mse']),f,indent=2)
