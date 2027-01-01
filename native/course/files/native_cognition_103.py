import torch, time
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(1)
N=16; D=24
# Random permutation graph, query start and requested hop count. No intermediate labels.
def batch(b,lo,hi,g):
 p=torch.rand(b,N,generator=g).argsort(1); s=torch.randint(N,(b,),generator=g); k=torch.randint(lo,hi+1,(b,),generator=g); y=s.clone(); ix=torch.arange(b)
 for j in range(hi): y=torch.where(k>j,p[ix,y],y)
 return p,s,k,y
class Model(nn.Module):
 def __init__(self,mode):
  super().__init__(); self.mode=mode; self.emb=nn.Embedding(N,D); self.q=nn.Linear(D,D); self.key=nn.Linear(D,D); self.val=nn.Linear(D,D); self.update=nn.GRUCell(D,D); self.out=nn.Linear(D,N); self.stop=nn.Linear(D+1,1)
 def forward(self,p,s,k,steps):
  keys=self.key(self.emb.weight); vals=self.val(self.emb(p)); h=self.emb(s); logits=[]; stops=[]
  for j in range(steps):
   a=(self.q(h)@keys.T/ D**.5).softmax(-1); r=torch.bmm(a[:,None],vals).squeeze(1); h=self.update(r,h); logits.append(self.out(h)); stops.append(self.stop(torch.cat([h,(k-j-1).float()[:,None]],1)).squeeze(1))
  z=torch.stack(logits,1); st=torch.stack(stops,1)
  if self.mode=='fixed': return z[:,-1],st
  return z[torch.arange(len(s)),k.clamp(max=steps)-1],st

def run():
 t=time.time(); print('Synthetic permutation graph; supervised hop count; final answer only for reasoning',flush=True)
 for mode in ['fixed','shared']:
  for seed in range(5):
   torch.manual_seed(seed); g=torch.Generator().manual_seed(100+seed); m=Model(mode); opt=torch.optim.AdamW(m.parameters(),lr=.003)
   for i in range(450):
    p,s,k,y=batch(64,1,3,g); z,st=m(p,s,k,3); loss=F.cross_entropy(z,y)
    if mode=='shared': loss=loss+.1*F.binary_cross_entropy_with_logits(st,(torch.arange(1,4)[None]>=k[:,None]).float())
    opt.zero_grad(); loss.backward(); opt.step()
   acc=[]; stop=[]
   with torch.no_grad():
    for hop in [1,2,3,4,6,8]:
     p,s,k,y=batch(1024,hop,hop,torch.Generator().manual_seed(999+hop)); z,st=m(p,s,k,3 if mode=='fixed' else hop); acc.append(round((z.argmax(1)==y).float().mean().item()*100,2)); stop.append(round(((st>0).float().argmax(1)==hop-1).float().mean().item()*100,2))
   print(mode,seed,sum(x.numel() for x in m.parameters()),acc, 'stop',stop,flush=True)
 print('seconds',time.time()-t,flush=True)
if __name__=='__main__': run()
