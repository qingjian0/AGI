import torch,json
from torch import nn
from pathlib import Path
torch.set_num_threads(1)
class Model(nn.Module):
 def __init__(self,kind):
  super().__init__(); self.kind=kind; self.enc=nn.Sequential(nn.Linear(3,32),nn.Tanh(),nn.Linear(32,16)); self.head=nn.Sequential(nn.Linear(18,32),nn.Tanh(),nn.Linear(32,1)) if kind=='mlp' else nn.Linear(16,8)
 def forward(self,x,y,q):
  h=self.enc(torch.cat([x,y],-1)).mean(1)
  if self.kind=='mlp': return self.head(torch.cat([q,h[:,None].expand(-1,q.shape[1],-1)],-1))
  a,b=q.unbind(-1); f=torch.stack([torch.ones_like(a),a,b,a*b,a*a,b*b,torch.sin(a),torch.cos(b)],-1);return (f*self.head(h)[:,None]).sum(-1,keepdim=True)
def batch(n,s,scale=1,novel=False):
 x=torch.randn(n,s,2);q=torch.randn(n,32,2)*scale; w=torch.randn(n,8,1); w=w*(torch.rand(n,8,1)<.35); 
 def f(z):
  a,b=z.unbind(-1); v=torch.stack([torch.ones_like(a),a,b,a*b,a*a,b*b,torch.sin(a),torch.cos(b)],-1); r=v@w;return r+(torch.sin(2*a)*b).unsqueeze(-1) if novel else r
 return x,f(x),q,f(q)
rows=[]
for seed in range(3):
 for kind in ['mlp','basis']:
  torch.manual_seed(seed);m=Model(kind);opt=torch.optim.Adam(m.parameters(),lr=.003)
  for i in range(800):
   x,y,q,t=batch(32,32);opt.zero_grad();loss=(m(x,y,q)-t).square().mean();loss.backward();opt.step()
  torch.save(m.state_dict(),Path(__file__).with_name(f'nc751_{kind}_{seed}.pt'))
  for s in [8,32,128]:
   for scale,novel in [(1,False),(2,False),(2,True)]:
    torch.manual_seed(10000+seed);x,y,q,t=batch(256,s,scale,novel)
    with torch.no_grad(): err=(m(x,y,q)-t).square().mean().item()
    rows.append(dict(seed=seed,kind=kind,s=s,scale=scale,novel=novel,mse=err,params=sum(p.numel() for p in m.parameters())))
Path(__file__).with_name('native_cognition_751_780_results.json').write_text(json.dumps(rows,indent=2))
for s in [8,32,128]:
 for scale,novel in [(1,False),(2,False),(2,True)]:
  print(s,scale,novel,*[(k,round(sum(r['mse'] for r in rows if r['kind']==k and r['s']==s and r['scale']==scale and r['novel']==novel)/3,5)) for k in ['mlp','basis']])
print([(k,next(r['params'] for r in rows if r['kind']==k)) for k in ['mlp','basis']])
