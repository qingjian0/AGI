import torch,time,json
from torch import nn
from native_cognition_109 import data,rules
import native_cognition_109 as base
torch.set_num_threads(1)
class Evidence(nn.Module):
 def __init__(self):
  super().__init__(); self.prior=nn.Parameter(torch.zeros(32)); self.strength=nn.Parameter(torch.tensor(0.))
 def forward(self,x,y,q,mode='learned'):
  x=torch.cat([x,torch.ones_like(x[:,:,:1])],-1); q=torch.cat([q,torch.ones_like(q[:,:1])],-1)
  mismatch=(((x@rules.T)%2)[:,:,:,None]!=y[:,:,None,:]).float().sum(1)
  prior=self.prior if mode=='learned' else torch.zeros_like(self.prior)
  strength=self.strength.exp() if mode=='learned' else torch.tensor(2.944439 if mode=='noise-aware' else 20.)
  w=(prior[None,:,None]-strength*mismatch).softmax(1)
  p=(((q@rules.T)%2)[:,:,None]*w).sum(1)
  return torch.logit(p.clamp(1e-6,1-1e-6))
def sample(g,b,ood,noise,n):
 base.n=n; x,y,q,t=data(g,b,ood); y=(y+(torch.rand(y.shape,generator=g)<noise))%2; return x,y,q,t
def evaluate(m,mode):
 out={}
 for ood in [False,True]:
  for noise in [0.,.05,.2]:
   for n in [4,12,24]:
    x,y,q,t=sample(torch.Generator().manual_seed(987+ood),2048,ood,noise,n)
    with torch.no_grad(): p=m(x,y,q,mode)>0
    out[str((ood,noise,n))]=[float((p==t).float().mean()),float((p==t).all(1).float().mean())]
 return out
if __name__=='__main__':
 start=time.time(); rows=[]
 for seed in range(5):
  m=Evidence(); g=torch.Generator().manual_seed(100+seed); opt=torch.optim.AdamW(m.parameters(),lr=.03)
  zero=evaluate(m,'learned')
  for i in range(300):
   x,y,q,t=sample(g,64,False,.05,12); loss=nn.functional.binary_cross_entropy_with_logits(m(x,y,q),t); opt.zero_grad(); loss.backward(); opt.step()
  rows.append(dict(seed=seed,zero=zero,trained=evaluate(m,'learned'),strength=m.strength.exp().item()))
 result=dict(rows=rows,hard=evaluate(m,'hard'),noise_aware=evaluate(m,'noise-aware'),seconds=time.time()-start)
 with open('/mnt/data/native_cognition_111_results.json','w') as f: json.dump(result,f,indent=2)
 for k in result['hard']:
  print(k,*[round(100*v,2) for v in [sum(r['zero'][k][1] for r in rows)/5,sum(r['trained'][k][1] for r in rows)/5,result['hard'][k][1],result['noise_aware'][k][1]]])
 print('seconds',result['seconds'],'strength',[r['strength'] for r in rows])
