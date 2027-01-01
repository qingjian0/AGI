import numpy as np, torch, csv, time
from torch import nn
from pathlib import Path
from itertools import combinations
p=Path(__file__).parent; torch.set_num_threads(1)
# Meta-learn a proposal prior over unknown Boolean programs, then update with evidence.
d=6; X=((np.arange(64)[:,None]>>np.arange(d))&1).astype(np.uint8)
levels={1:{tuple(X[:,i]):f'x{i}' for i in range(d)}}; seen=dict(levels[1])
for s in (3,5,7):
 out={}
 for a in range(1,s-1,2):
  for u,us in levels[a].items():
   for v,vs in levels[s-1-a].items():
    for op,fn in [('^',np.bitwise_xor),('&',np.bitwise_and)]:
     k=tuple(fn(u,v))
     if k not in seen and k not in out: out[k]=f'({us}{op}{vs})'
 levels[s]=out; seen.update(out)
H=np.array(list(seen),dtype=np.uint8); sizes=np.array([s for s,l in levels.items() for _ in l]); N=len(H)
# Learn amortized query-conditioned posterior over a fixed program dictionary.
rows=[]
for seed in range(3):
 rng=np.random.default_rng(337+seed); torch.manual_seed(seed)
 ids=rng.permutation(N); train=ids[:int(.8*N)]; test=ids[int(.8*N):]
 # Neural predictor scores each program by shared features, not a class-specific output.
 net=nn.Sequential(nn.Linear(5,32),nn.Tanh(),nn.Linear(32,1)); opt=torch.optim.Adam(net.parameters(),lr=.005)
 def features(obs,y):
  err=(H[:,obs]!=y).sum(1); return np.stack([err/len(obs),sizes/7,H.mean(1),np.full(N,len(obs)/32),np.full(N,y.mean())],1).astype('float32')
 for step in range(500):
  target=rng.choice(train); obs=rng.choice(64,int(rng.choice([8,16,24])),replace=False); y=H[target,obs].copy(); y^=(rng.random(len(obs))<.1).astype(np.uint8)
  logits=net(torch.from_numpy(features(obs,y))).squeeze(); loss=nn.functional.cross_entropy(logits[None],torch.tensor([target])); opt.zero_grad(); loss.backward(); opt.step()
 torch.save(net.state_dict(),p/f'native_cognition_337_seed{seed}.pt')
 for noise in (0,.1,.2):
  for n in (8,16,24,32):
   vals=[]
   for _ in range(100):
    t=rng.choice(test); obs=rng.choice(64,n,replace=False); te=np.setdiff1d(np.arange(64),obs); y=H[t,obs].copy(); y^=(rng.random(n)<noise).astype(np.uint8)
    f=features(obs,y); err=f[:,0]*n
    with torch.no_grad(): logits=net(torch.from_numpy(f)).numpy().ravel()
    # Same dictionary for every baseline; Bayesian model average with known noise.
    eps=max(noise,.0001); z=-err*np.log((1-eps)/eps); w=np.exp(z-z.max()); w/=w.sum()
    wn=np.exp(logits-logits.max()); wn/=wn.sum()
    preds=[H[np.argmin(err)],H[np.argmin(err+.25*sizes)],(w@H>=.5),(wn@H>=.5),H[np.argmax(logits)]]
    vals.append([np.mean(q[te]==H[t,te]) for q in preds])
   a=np.array(vals); rows.append([seed,noise,n,*a.mean(0)])
with open(p/'native_cognition_batch_337_results.csv','w') as f:
 w=csv.writer(f); w.writerow(['seed','noise','samples','min_error','size_penalty','bayes_known_noise','neural_average','neural_map']); w.writerows(rows)
a=np.array(rows); print('library',N,'parameters',sum(x.numel() for x in net.parameters()));
for noise in (0,.1,.2):
 for n in (8,16,24,32): print(noise,n,np.round(a[(a[:,1]==noise)&(a[:,2]==n),3:].mean(0)*100,2))
