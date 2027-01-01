import torch,json,time
from native_cognition_111 import Evidence,sample,rules
from torch import nn
torch.set_num_threads(1)
def predict(m,x,y,q,noise):
 x=torch.cat([x,torch.ones_like(x[:,:,:1])],-1); q=torch.cat([q,torch.ones_like(q[:,:1])],-1)
 e=(((x@rules.T)%2)[:,:,:,None]!=y[:,:,None,:]).float().sum(1)
 l=-m.strength.exp()*e
 a=m.prior.log_softmax(0)[None,:,None]+l; b=l-torch.log(torch.tensor(32.))
 # shared environment indicator across output bits
 g=(a.logsumexp(1)-b.logsumexp(1)).sum(1).sigmoid()
 v=((q@rules.T)%2)[:,:,None]
 p=(a.softmax(1)*v).sum(1); u=(b.softmax(1)*v).sum(1)
 return [p,u,g[:,None]*p+(1-g[:,None])*u],g
start=time.time(); rows=[]
for seed in range(5):
 m=Evidence(); opt=torch.optim.AdamW(m.parameters(),lr=.03); gen=torch.Generator().manual_seed(100+seed)
 for i in range(300):
  x,y,q,t=sample(gen,64,False,.05,12); loss=nn.functional.binary_cross_entropy_with_logits(m(x,y,q),t); opt.zero_grad(); loss.backward(); opt.step()
 out={}
 with torch.no_grad():
  for ood in [False,True]:
   for noise in [0.,.05,.2]:
    for n in [4,12,24]:
     x,y,q,t=sample(torch.Generator().manual_seed(987+ood),2048,ood,noise,n); ps,g=predict(m,x,y,q,noise)
     out[str((ood,noise,n))]=[float(((p>.5)==t).all(1).float().mean()) for p in ps]+[g.mean().item()]
 rows.append(out)
means={k:[sum(r[k][j] for r in rows)/5 for j in range(4)] for k in rows[0]}
result=dict(rows=rows,means=means,seconds=time.time()-start)
with open('/mnt/data/native_cognition_112_results.json','w') as f:json.dump(result,f,indent=2)
for k,v in means.items():print(k,*[round(z*100,2) for z in v])
print('seconds',result['seconds'])
