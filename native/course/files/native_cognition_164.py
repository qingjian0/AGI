"""Online binary state memory. Truth used only by simulator and evaluator."""
import numpy as np,json
def run(seed):
    r=np.random.default_rng(seed)
    n=128
    base=r.choice([-1,1],n); other=-base
    # A -> B -> A, followed by a novel noisy regime.
    states=np.stack([base,other,base,r.choice([-1,1],n)])
    y=np.repeat(states,100,axis=0)
    x=y*np.where(r.random(y.shape)<.2,-1,1)
    names=['all','window','decay','adaptive','archive']
    results={}
    for mode in names:
        mem=np.zeros(n);hist=[];archive=[];active=None
        out=[]
        for t,z in enumerate(x):
            if mode=='archive':
                if t%16==0:
                    block=np.mean(x[max(0,t-16):t],axis=0) if t else np.zeros(n)
                    if t:
                        if archive:
                            dist=[np.mean((v-block)**2) for v in archive]
                            if min(dist)<.35: active=int(np.argmin(dist))
                            else: archive.append(block.copy());active=len(archive)-1
                        else: archive.append(block.copy());active=0
                pred=np.sign(archive[active]) if active is not None else np.zeros(n)
            else:
                pred=np.sign(mem)
            out.append(pred)
            if mode=='all': mem+=z
            elif mode=='window':
                mem+=z
                if t>=16: mem-=x[t-16]
            elif mode=='decay': mem=.9*mem+z
            elif mode=='adaptive':
                surprise=np.mean(np.sign(mem)!=z)
                mem=(.15 if surprise>.55 else .94)*mem+z
            elif mode=='archive' and active is not None:
                pass
        out=np.array(out)
        results[mode]={'accuracy':(out==y).reshape(4,100,n).mean((1,2)).tolist(),
          'first16':(out==y).reshape(4,100,n)[:,:16].mean((1,2)).tolist(),
          'stored_vectors':len(archive) if mode=='archive' else (16 if mode=='window' else 1)}
    return results
if __name__=='__main__':
    rows=[run(i) for i in range(5)]
    mean={m:{k:np.mean([r[m][k] for r in rows],axis=0).tolist() for k in rows[0][m]} for m in rows[0]}
    print(json.dumps(mean,indent=2))
    with open('native_cognition_164_results.json','w') as f: json.dump(dict(mean=mean,raw=rows),f,indent=2)
