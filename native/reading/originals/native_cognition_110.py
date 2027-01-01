import torch,json,time
from torch import nn
from native_cognition_109 import data,exact,Direct,evaluate
import native_cognition_109 as old
torch.set_num_threads(1)
class RHR(nn.Module):
 def __init__(self,rounds=4):
  super().__init__(); self.rounds=rounds; self.update=nn.Sequential(nn.Linear(11,48),nn.Tanh(),nn.Linear(48,5)); self.init=nn.Parameter(torch.zeros(5))
 def forward(self,x,y,q):
  x=torch.cat([x,torch.ones_like(x[:,:,:1])],-1); q=torch.cat([q,torch.ones_like(q[:,:1])],-1)
  h=self.init.expand(x.shape[0],4,5)
  for _ in range(self.rounds):
   p=h.sigmoid(); pred=(1-(1-2*x[:,:,None,:]*p[:,None,:,:]).prod(-1))/2
   e=y-pred
   features=torch.cat([x[:,:,None,:].expand(-1,-1,4,-1),h[:,None,:,:].expand(-1,x.shape[1],-1,-1),e[:,:,:,None]],-1)
   h=h+self.update(features).mean(1)
  p=h.sigmoid(); prob=(1-(1-2*p*q[:,None,:]).prod(-1))/2
  return torch.logit(prob.clamp(1e-6,1-1e-6))
if __name__=='__main__':
 start=time.time(); rows=[]
 for seed in range(5):
  for rounds in [1,4]:
   torch.manual_seed(seed); m=RHR(rounds); g=torch.Generator().manual_seed(seed+100); opt=torch.optim.AdamW(m.parameters(),lr=.003)
   row=dict(seed=seed,rounds=rounds,params=sum(p.numel() for p in m.parameters()),zero=[evaluate(m,o) for o in [False,True]])
   for i in range(300):
    x,y,q,t=data(g,64); loss=nn.functional.binary_cross_entropy_with_logits(m(x,y,q),t); opt.zero_grad(); loss.backward(); opt.step()
   row['trained']=[evaluate(m,o) for o in [False,True]]; rows.append(row); print(row,flush=True)
   with open('/mnt/data/native_cognition_110_results.json','w') as f: json.dump(dict(rows=rows,exact=[evaluate(exact,o) for o in [False,True]],seconds=time.time()-start),f,indent=2)
