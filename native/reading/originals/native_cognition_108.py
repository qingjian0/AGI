import torch,time
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(1)
N,D=256,32
class Model(nn.Module):
 def __init__(self,shared):
  super().__init__(); self.e=nn.Embedding(N,D); self.v=self.e if shared else nn.Embedding(N,D)
 def forward(self,p,s,h,temp=12):
  k=F.normalize(self.e.weight[:p.shape[1]],dim=-1); v=F.normalize(self.v(p),dim=-1); q=k[s]
  for _ in range(h):
   a=(q@k.T*temp).softmax(-1); q=F.normalize(torch.bmm(a[:,None,:],v).squeeze(1),dim=-1)
  return q@k.T*temp

def batch(n,b,h,g,chain=False):
 order=torch.rand(b,n,generator=g).argsort(-1)
 if chain:
  p=torch.empty_like(order); p.scatter_(1,order,torch.cat([order[:,1:],order[:,-1:]],1)); s=order[:,0]; y=order[:,h]
 else:
  p=order; s=torch.randint(n,(b,),generator=g); y=s.clone()
  for _ in range(h): y=p.gather(1,y[:,None]).squeeze(1)
 return p,s,y

def test(m,seed):
 out=[]
 with torch.no_grad():
  for n,h,chain in [(64,3,False),(256,256,False),(64,63,True),(256,128,True),(256,255,True)]:
   p,s,y=batch(n,128,h,torch.Generator().manual_seed(seed+900),chain); out.append(round(100*(m(p,s,h).argmax(-1)==y).float().mean().item(),4))
 return out
if __name__=='__main__':
 start=time.time(); results={}
 for shared in [False,True]:
  for seed in range(5):
   torch.manual_seed(seed); m=Model(shared); opt=torch.optim.AdamW(m.parameters(),lr=.01); g=torch.Generator().manual_seed(seed+100)
   for stage in ['zero','trained']:
    if stage=='trained':
     for t in range(150):
      h=1+t%3; p,s,y=batch(64,32,h,g); loss=F.cross_entropy(m(p,s,h),y); opt.zero_grad(); loss.backward(); opt.step()
    v=test(m,seed); results.setdefault((shared,stage),[]).append(v); print(shared,stage,seed,v,flush=True)
 for key,vals in results.items(): print('mean',key,torch.tensor(vals).mean(0).tolist())
 print('seconds',time.time()-start)
