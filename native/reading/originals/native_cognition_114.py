import numpy as np,json,time
from pathlib import Path
rng0=np.arange(32); X=((np.arange(16)[:,None]>>np.arange(4))&1); H=((rng0[:,None]>>np.arange(5))&1); Y=(X@H[:,:4].T+H[:,4])%2

def ent(p):
 p=np.clip(p,1e-12,1-1e-12);return -p*np.log2(p)-(1-p)*np.log2(1-p)
def run(seed,noise,mode,n=512):
 rng=np.random.default_rng(seed); truth=rng.integers(32,size=n); flips=rng.random((n,12))<noise; random=rng.integers(16,size=(n,12)); w=np.ones((n,32))/32; rows=np.arange(n); out={}
 for t in range(12):
  p=w@Y.T; score=ent(.05+.9*p)-ent(.05)
  a=random[:,t] if mode=='random' else (score+rng.random(score.shape)*1e-10).argmax(1)
  obs=Y[a,truth]^flips[:,t]; w*=np.where(Y[a]==obs[:,None],.95,.05);w/=w.sum(1,keepdims=True)
  if t+1 in (4,8,12):
   pred=(w@Y.T>=.5); out[t+1]=[float(np.mean(pred==Y[:,truth].T)),float(np.mean(np.all(pred==Y[:,truth].T,axis=1))),float(np.mean(-np.sum(w*np.log2(np.maximum(w,1e-300)),axis=1)))]
 return out
if __name__=='__main__':
 start=time.time(); result={}
 for noise in (0,.05,.2):
  for mode in ('random','active'):
   runs=[run(s,noise,mode) for s in range(5)]; result[f'{noise}_{mode}']={k:np.mean([r[k] for r in runs],axis=0).tolist() for k in (4,8,12)}
 result['seconds']=time.time()-start; Path(__file__).with_name('native_cognition_114_results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
