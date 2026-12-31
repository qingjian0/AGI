import torch
from torch import nn
torch.set_num_threads(1)
class Net(nn.Module):
 def __init__(self,kind):
  super().__init__(); self.kind=kind
  if kind=='mlp': self.net=nn.Sequential(nn.Linear(8,32),nn.Tanh(),nn.Linear(32,1))
  else:
   self.a=nn.Linear(8,12); self.b=nn.Linear(8,12); self.c=nn.Linear(8,12); self.d=nn.Linear(8,12); self.out=nn.Linear(48,1)
 def forward(self,x):
  if self.kind=='mlp': return self.net(x).squeeze(-1)
  a=self.a(x); b=a*self.b(x); c=b*self.c(x); d=c*self.d(x)
  return self.out(torch.cat([a,b,c,d],-1)).squeeze(-1)
def f(x,k):
 a=x[:,0]*x[:,1]; b=x[:,2]*x[:,3]*x[:,4]; c=x[:,0]*x[:,2]*x[:,5]*x[:,6]
 return [a,b,c,a+b+c][k]
for n in [128,512]:
 for k in range(4):
  for kind in ['mlp','recursive']:
   rows=[]
   for seed in range(3):
    torch.manual_seed(seed); x=torch.randn(n,8); t=torch.randn(1024,8); u=torch.randn(1024,8)*2
    m=Net(kind); opt=torch.optim.Adam(m.parameters(),lr=.008)
    for step in range(400):
     opt.zero_grad(); loss=(m(x)-f(x,k)).square().mean();loss.backward();opt.step()
    with torch.no_grad(): rows.append([(m(t)-f(t,k)).square().mean().item(),(m(u)-f(u,k)).square().mean().item()])
   print(n,k,kind,sum(p.numel() for p in m.parameters()),*[sum(r[i] for r in rows)/3 for i in range(2)],flush=True)
