import torch,json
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
  a,b,c,d=[p(x) for p in self.p]
  if self.k=='poly': h=[a,a*b,a*b*c,a*b*c*d]
  elif self.k=='fourier': h=[torch.sin(a),torch.cos(b),torch.sin(c),torch.cos(d)]
  elif self.k=='hybrid': h=[a,a*b,a*b*c,torch.sin(d)]
  else: h=[a,a*b,torch.sin(c),torch.sin(c)*d]
  return self.o(torch.cat(h,-1)).squeeze(-1)
def f(x,k):
 a,b,c,d=x[:,:4].T
 return [a*b*c,torch.sin(2*a)+torch.cos(b),a*b+torch.sin(2*c),a*torch.sin(2*b),a/(1+b*b)][k]
if __name__=='__main__':
 rows=[]
 for k in range(5):
  for kind in ['mlp','poly','fourier','hybrid','composite']:
   for seed in range(3):
    torch.manual_seed(seed); x=torch.randn(512,8); t=torch.randn(1024,8); u=torch.randn(1024,8)*2
    m=Net(kind); opt=torch.optim.Adam(m.parameters(),lr=.008)
    for step in range(200):
     opt.zero_grad(); loss=(m(x)-f(x,k)).square().mean(); loss.backward();opt.step()
    with torch.no_grad(): rows.append(dict(task=k,model=kind,seed=seed,params=sum(p.numel() for p in m.parameters()),id=(m(t)-f(t,k)).square().mean().item(),ood=(m(u)-f(u,k)).square().mean().item()))
    with open('/mnt/data/native_cognition_691_720_results.json','w') as out: json.dump(rows,out,indent=2)
    torch.save(m.state_dict(),f'/mnt/data/nc691_weights/{k}_{kind}_{seed}.pt')
