import torch,time
from torch import nn
import torch.nn.functional as F
from native_cognition_103 import Model,batch
import numpy as np
torch.set_num_threads(1)
def run():
 t=time.time(); results={}
 for mode in ['direct','curriculum','auxiliary']:
  rows=[]
  for seed in range(5):
   torch.manual_seed(seed); g=torch.Generator().manual_seed(100+seed); m=Model('shared'); opt=torch.optim.AdamW(m.parameters(),lr=.003)
   for i in range(300):
    p,s,k,y=batch(64,1,1 if mode=='curriculum' and i<100 else 3,g)
    keys=m.key(m.emb.weight); vals=m.val(m.emb(p)); h=m.emb(s); z=[]; labels=[]; cur=s
    for j in range(3):
     a=(m.q(h)@keys.T/24**.5).softmax(-1); h=m.update(torch.bmm(a[:,None],vals).squeeze(1),h); z.append(m.out(h)); cur=p[torch.arange(len(s)),cur]; labels.append(cur)
    z=torch.stack(z,1); loss=F.cross_entropy(z[torch.arange(len(s)),k-1],y)
    if mode=='auxiliary': loss=loss+F.cross_entropy(z.flatten(0,1),torch.stack(labels,1).flatten())
    opt.zero_grad(); loss.backward(); opt.step()
   acc=[]
   with torch.no_grad():
    for hop in [1,3,8,16,32,64]:
     p,s,k,y=batch(512,hop,hop,torch.Generator().manual_seed(999+hop)); z,_=m(p,s,k,hop); acc.append(100*(z.argmax(1)==y).float().mean().item())
   rows.append(acc); print(mode,seed,np.round(acc,2),flush=True)
  results[mode]=np.array(rows); print('mean',mode,np.round(results[mode].mean(0),2),'64hop>=99%',sum(results[mode][:,-1]>=99),flush=True)
 print('seconds',time.time()-t,flush=True)
if __name__=='__main__': run()
