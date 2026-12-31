import torch,json
from torch import nn
from native_cognition_691_720 import f
torch.set_num_threads(1)
# Fit candidate mechanisms on identical support; choose using held-out support, not test labels.
from native_cognition_691_720 import Net
rows=[]
for task in range(5):
 for seed in range(3):
  torch.manual_seed(seed+100); x=torch.randn(512,8); t=torch.randn(1024,8); u=torch.randn(1024,8)*2
  for n in [128,512]:
   a=x[:n*3//4]; v=x[n*3//4:n]; scores=[]; preds=[]
   for kind in ['mlp','poly','fourier','hybrid','composite']:
    torch.manual_seed(seed); m=Net(kind); opt=torch.optim.Adam(m.parameters(),lr=.008)
    for step in range(150):
     opt.zero_grad(); loss=(m(a)-f(a,task)).square().mean();loss.backward();opt.step()
    with torch.no_grad():
     scores.append((m(v)-f(v,task)).square().mean().item());preds.append(m(u))
   p=torch.stack(preds); y=f(u,task); err=(p-y).square().mean(1); idx=min(range(5),key=lambda j:scores[j]); w=torch.softmax(-torch.log(torch.tensor(scores)+1e-8),0)
   rows.append(dict(task=task,seed=seed,n=n,selected=idx,validation=scores,ood=err.tolist(),hard=err[idx].item(),soft=((w[:,None]*p).sum(0)-y).square().mean().item()))
json.dump(rows,open('/mnt/data/native_cognition_721_750_results.json','w'),indent=2)
