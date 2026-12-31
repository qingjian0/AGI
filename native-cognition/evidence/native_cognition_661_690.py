import torch, json
from torch import nn
torch.set_num_threads(1)
class Net(nn.Module):
 def __init__(self,k):
  super().__init__(); self.k=k
  if k=='mlp': self.m=nn.Sequential(nn.Linear(8,48),nn.Tanh(),nn.Linear(48,1))
  else:
   self.p=nn.ModuleList(nn.Linear(8,12) for _ in range(4)); self.o=nn.Linear(48,1)
 def forward(self,x):
  if self.k=='mlp': return self.m(x).squeeze(-1)
  h=self.p[0](x); a=[h]
  for p in self.p[1:]: h=h*p(x); a.append(h)
  return self.o(torch.cat(a,-1)).squeeze(-1)
def f(x,k):
 a=x[:,0]*x[:,1]; b=x[:,2]*x[:,3]*x[:,4]; c=x[:,0]*x[:,2]*x[:,5]*x[:,6]
 return [a+b+c,torch.sin(2*x[:,0])+torch.cos(x[:,1]),b][k]
rows=[]
for n in [128,512]:
 for k in range(3):
  for kind in ['mlp','recursive','regularized']:
   for seed in range(3):
    torch.manual_seed(seed); x=torch.randn(n,8); t=torch.randn(1024,8); u=torch.randn(1024,8)*2
    m=Net(kind); opt=torch.optim.Adam(m.parameters(),lr=.008)
    for step in range(250):
     opt.zero_grad(); loss=(m(x)-f(x,k)).square().mean()
     if kind=='regularized': loss=loss+.001*(m.o.weight.reshape(4,12).abs().mean(1)*torch.arange(1,5)).sum()
     loss.backward();opt.step()
    with torch.no_grad(): rows.append(dict(n=n,task=k,model=kind,seed=seed,params=sum(p.numel() for p in m.parameters()),id=(m(t)-f(t,k)).square().mean().item(),ood=(m(u)-f(u,k)).square().mean().item()))
    with open('/mnt/data/native_cognition_661_690_results.json','w') as out: json.dump(rows,out,indent=2)
