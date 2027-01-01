import torch,itertools,json,time
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(1)
T=torch.tensor(list(itertools.product(range(2),repeat=6)),dtype=torch.float32)
B=torch.tensor([(a,b,c) for a in range(6) for b in range(a+1,6) for c in range(6) if c not in (a,b)])
Y=((T[:,B[:,0]]*T[:,B[:,1]]+T[:,B[:,2]])%2).T.contiguous()
train=torch.arange(60)[torch.arange(60)%3!=0]; test=torch.arange(60)[torch.arange(60)%3==0]
def batch(n,ids,g,k=16):
 h=ids[torch.randint(len(ids),(n,),generator=g)]; ix=torch.randint(64,(n,k),generator=g); q=torch.randint(64,(n,),generator=g)
 return h,ix,q,Y[h[:,None],ix],Y[h,q]
class SharedEvidence(nn.Module):
 def __init__(self):
  super().__init__(); self.scorer=nn.Sequential(nn.Linear(2,16),nn.Tanh(),nn.Linear(16,1))
 def forward(self,ix,obs,q):
  pred=Y[:,ix].permute(1,0,2); mismatch=(pred!=obs[:,None,:]).float().mean(-1)
  feat=torch.stack((1-mismatch,mismatch),-1)
  logits=self.scorer(feat).squeeze(-1)*16
  weights=logits.softmax(-1)
  querypred=Y[:,q].T
  probability=(weights*querypred).sum(-1).clamp(1e-5,1-1e-5)
  return probability,logits
@torch.no_grad()
def evaluate(m,ids,seed,k=16,n=1024):
 h,ix,q,obs,target=batch(n,ids,torch.Generator().manual_seed(seed),k)
 p,logits=m(ix,obs,q)
 mismatch=(Y[:,ix].permute(1,0,2)!=obs[:,None,:]).sum(-1)
 oracle=mismatch.argmin(-1)
 return {'binding':round((logits.argmax(-1)==h).float().mean().item(),5),'query':round(((p>=.5)==target.bool()).float().mean().item(),5),'oracle_binding':round((oracle==h).float().mean().item(),5),'mean_nll':round(F.binary_cross_entropy(p,target).item(),5)}
start=time.time(); rows=[]
for s in range(5):
 torch.manual_seed(s); g=torch.Generator().manual_seed(100+s); model=SharedEvidence(); opt=torch.optim.AdamW(model.parameters(),lr=.004)
 before={z:evaluate(model,ids,999+s) for z,ids in [('train',train),('ood',test)]}
 for j in range(300):
  h,ix,q,obs,target=batch(64,train,g)
  p,_=model(ix,obs,q)
  loss=F.binary_cross_entropy(p,target)
  opt.zero_grad();loss.backward();opt.step()
 after={z:evaluate(model,ids,999+s) for z,ids in [('train',train),('ood',test)]}
 rows.append({'seed':s,'before':before,'after':after,'last_loss':round(loss.item(),5)})
 print('seed',s,'OOD',after['ood'],flush=True)
result={'params':sum(p.numel() for p in model.parameters()),'updates':1500,'training_tasks':96000,'rows':rows,'seconds':round(time.time()-start,3),'caveats':'Candidate truth tables and target operator template are supplied; supervised query prediction only; no free-form concept discovery.'}
with open('/mnt/data/native_cognition_120_results.json','w') as f:json.dump(result,f,indent=2)
print('SUMMARY',json.dumps(result),flush=True)
