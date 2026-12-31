import torch
from torch import nn
from pathlib import Path
torch.set_num_threads(1)
class Net(nn.Module):
 def __init__(self,kind):
  super().__init__(); self.kind=kind
  if kind=='mlp': self.net=nn.Sequential(nn.Linear(8,32),nn.Tanh(),nn.Linear(32,1))
  else:
   self.a=nn.Linear(8,16); self.b=nn.Linear(8,16); self.out=nn.Linear(16,1)
 def forward(self,x):
  return (self.net(x) if self.kind=='mlp' else self.out(self.a(x)*self.b(x))).squeeze(-1)
rows=[]
for n in [32,128,512]:
 for task in ['quadratic','cubic']:
  for kind in ['mlp','bilinear']:
   errs=[]; oods=[]
   for seed in range(5):
    torch.manual_seed(seed); x=torch.randn(n,8); t=torch.randn(2048,8); u=torch.randn(2048,8)*2
    def f(x): return x[:,0]*x[:,1]+.5*x[:,2]*x[:,3] if task=='quadratic' else x[:,0]*x[:,1]*x[:,2]
    m=Net(kind); opt=torch.optim.Adam(m.parameters(),lr=.01)
    for step in range(600):
     opt.zero_grad(); loss=(m(x)-f(x)).square().mean(); loss.backward();opt.step()
    with torch.no_grad(): errs.append((m(t)-f(t)).square().mean().item());oods.append((m(u)-f(u)).square().mean().item())
   row=(n,task,kind,sum(errs)/5,sum(oods)/5,sum(p.numel() for p in m.parameters())); rows.append(row);print(*row,flush=True)
   if n==512 and task=='quadratic':torch.save(m.state_dict(),Path(__file__).with_name('nc601_'+kind+'.pt'))
