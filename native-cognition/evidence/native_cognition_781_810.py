import torch,json
from pathlib import Path
from torch import nn
torch.set_num_threads(1)
P=Path(__file__).parent
def basis(x):
 a,b=x.unbind(-1);return torch.stack([torch.ones_like(a),a,b,a*b,a*a,b*b,a.sin(),b.cos()],-1)
def batch(s,scale=1,novel=False,n=64):
 x=torch.randn(n,s,2);q=torch.randn(n,32,2)*scale;w=torch.randn(n,8,1)*(torch.rand(n,8,1)<.35)
 def f(z):return basis(z)@w+(torch.sin(2*z[...,0])*z[...,1]).unsqueeze(-1)*novel
 return x,f(x),q,f(q)
class Features(nn.Module):
 def __init__(self):super().__init__();self.net=nn.Sequential(nn.Linear(2,32),nn.Tanh(),nn.Linear(32,8))
 def forward(self,x):return self.net(x)
def predict(fn,x,y,q,lam=.001):
 a=fn(x);b=fn(q);at=a.transpose(-1,-2);w=torch.linalg.solve(at@a+lam*torch.eye(a.shape[-1]),at@y);return b@w
rows=[]
for seed in range(3):
 torch.manual_seed(seed);m=Features();opt=torch.optim.Adam(m.parameters(),lr=.003)
 for i in range(500):
  x,y,q,t=batch(32,n=32);opt.zero_grad();loss=(predict(m,x,y,q)-t).square().mean();loss.backward();opt.step()
 torch.save(m.state_dict(),P/f'nc781_{seed}.pt')
 for s in [8,32,128]:
  for scale,novel in [(1,False),(2,False),(2,True)]:
   torch.manual_seed(10000+seed);x,y,q,t=batch(s,scale,novel,n=256)
   with torch.no_grad():
    for k,fn in [('fixed',basis),('learned',m),('expanded',lambda z:torch.cat([basis(z),(torch.sin(2*z[...,0])*z[...,1]).unsqueeze(-1)],-1))]:
     rows.append(dict(seed=seed,s=s,scale=scale,novel=novel,kind=k,mse=(predict(fn,x,y,q)-t).square().mean().item()))
(P/'native_cognition_781_810_results.json').write_text(json.dumps(rows,indent=2))
for s in [8,32,128]:
 for scale,novel in [(1,False),(2,False),(2,True)]:
  print(s,scale,novel,*[round(sum(r['mse'] for r in rows if (r['s'],r['scale'],r['novel'],r['kind'])==(s,scale,novel,k))/3,6) for k in ['fixed','learned','expanded']])
