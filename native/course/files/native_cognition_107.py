import torch, time
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(1)
N=256; D=32
class Model(nn.Module):
 def __init__(self,shared):
  super().__init__(); self.e=nn.Embedding(N,D); self.v=self.e if shared else nn.Embedding(N,D); self.shared=shared
 def forward(self,p,s,h):
  k=F.normalize(self.e.weight[:p.shape[1]],dim=-1); v=F.normalize(self.v(p),dim=-1); q=k[s]
  for _ in range(h):
   a=(q[:,None,:]*k).sum(-1).mul(12).softmax(-1); q=F.normalize(torch.bmm(a[:,None,:],v).squeeze(1),dim=-1)
  return q@k.T*12

def batch(n,b,h,g):
 p=torch.rand(b,n,generator=g).argsort(-1); s=torch.randint(n,(b,),generator=g); y=s.clone()
 for _ in range(h): y=p.gather(1,y[:,None]).squeeze(1)
 return p,s,y
start=time.time()
for shared in [False,True]:
 for seed in range(5):
  torch.manual_seed(seed); m=Model(shared); opt=torch.optim.AdamW(m.parameters(),lr=.01); g=torch.Generator().manual_seed(seed+100)
  for t in range(150):
   h=1+t%3; p,s,y=batch(64,32,h,g); loss=F.cross_entropy(m(p,s,h),y); opt.zero_grad(); loss.backward(); opt.step()
  vals=[]
  with torch.no_grad():
   for n,h in [(64,3),(64,64),(64,256),(128,64),(256,256)]:
    p,s,y=batch(n,128,h,torch.Generator().manual_seed(seed+900)); vals.append(round((m(p,s,h).argmax(-1)==y).float().mean().item()*100,3))
  print(shared,seed,sum(p.numel() for p in m.parameters()),vals,flush=True)
print('seconds',time.time()-start)
