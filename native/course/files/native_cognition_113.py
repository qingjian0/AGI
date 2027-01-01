import torch,json,time
from native_cognition_111 import Evidence,sample,rules
from torch import nn
torch.set_num_threads(1)
start=time.time(); rows=[]
grid=torch.tensor([.001,.02,.05,.1,.2,.3,.4,.49])
for seed in range(5):
 m=Evidence(); opt=torch.optim.AdamW(m.parameters(),lr=.03); gen=torch.Generator().manual_seed(100+seed)
 for i in range(300):
  x,y,q,t=sample(gen,64,False,.05,12); loss=nn.functional.binary_cross_entropy_with_logits(m(x,y,q),t); opt.zero_grad(); loss.backward(); opt.step()
 out={}
 with torch.no_grad():
  for ood in [False,True]:
   for noise in [0.,.05,.2,.4]:
    for n in [4,12,24]:
     x,y,q,t=sample(torch.Generator().manual_seed(987+ood),1024,ood,noise,n)
     x=torch.cat([x,torch.ones_like(x[:,:,:1])],-1); q=torch.cat([q,torch.ones_like(q[:,:1])],-1)
     e=(((x@rules.T)%2)[:,:,:,None]!=y[:,:,None,:]).float().sum(1); v=((q@rules.T)%2)[:,:,None]
     prior=torch.stack([m.prior.log_softmax(0),torch.full((32,),-torch.log(torch.tensor(32.)).item())])
     def infer(eps):
      l=e[:,None,None,:,:]*eps[None,:,None,None,None].log()+(n-e[:,None,None,:,:])*(1-eps[None,:,None,None,None]).log()
      a=l+prior[None,None,:,:,None]; z=a.logsumexp(3).sum(-1); w=z.flatten(1).softmax(1).reshape_as(z)
      p=(a.softmax(3)*v[:,None,None,:,:]).sum(3); pred=(p*w[:,:,:,None]).sum((1,2)); est=(w.sum(2)*eps).sum(1)
      return pred,est
     fixed,_=infer(torch.tensor([.05])); adaptive,est=infer(grid); oracle,_=infer(torch.tensor([max(.001,noise)]))
     out[str((ood,noise,n))]=[float(((p>.5)==t).all(1).float().mean()) for p in [fixed,adaptive,oracle]]+[est.mean().item(),(est-noise).abs().mean().item()]
 rows.append(out)
means={k:[sum(r[k][j] for r in rows)/5 for j in range(5)] for k in rows[0]}
result=dict(rows=rows,means=means,seconds=time.time()-start)
with open('/mnt/data/native_cognition_113_results.json','w') as f:json.dump(result,f,indent=2)
for k,v in means.items():print(k,*[round(z*100,2) for z in v])
print('seconds',result['seconds'])
