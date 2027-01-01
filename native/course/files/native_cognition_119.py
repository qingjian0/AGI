import torch,itertools,json,time
from torch import nn
torch.set_num_threads(1)
T=torch.tensor(list(itertools.product(range(2),repeat=6))).float()
B=torch.tensor([(a,b,c) for a in range(6) for b in range(a+1,6) for c in range(6) if c not in (a,b)])
Y=((T[:,B[:,0]]*T[:,B[:,1]]+T[:,B[:,2]])%2).T
train=torch.arange(60)[torch.arange(60)%3!=0]; test=torch.arange(60)[torch.arange(60)%3==0]
def batch(n,ids,g,k=16):
 h=ids[torch.randint(len(ids),(n,),generator=g)]; ix=torch.randint(64,(n,k),generator=g); y=Y[h[:,None],ix]; return T[ix],y,h,ix
class Net(nn.Module):
 def __init__(self):
  super().__init__(); self.enc=nn.Sequential(nn.Linear(7,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU()); self.out=nn.Linear(64,60)
 def forward(self,x,y): return self.out(self.enc(torch.cat((x,y[...,None]),-1)).mean(1))
def ev(m,ids,seed):
 x,y,h,ix=batch(1024,ids,torch.Generator().manual_seed(seed)); pred=m(x,y).argmax(1); exact=(pred==h).float().mean().item(); err=(Y[:,ix].permute(1,0,2)!=y[:,None]).sum(2); oracle=err.argmin(1); return [exact,(oracle==h).float().mean().item()]
rows=[]; start=time.time()
for s in range(5):
 torch.manual_seed(s); g=torch.Generator().manual_seed(s+100); m=Net(); opt=torch.optim.AdamW(m.parameters(),lr=.003); before=[ev(m,i,999) for i in (train,test)]
 for j in range(400):
  x,y,h,_=batch(64,train,g); loss=nn.functional.cross_entropy(m(x,y),h); opt.zero_grad();loss.backward();opt.step()
 rows.append(dict(seed=s,before=before,after=[ev(m,i,999) for i in (train,test)]))
result=dict(rows=rows,params=sum(p.numel() for p in m.parameters()),seconds=time.time()-start)
print(json.dumps(result,indent=2));open('/mnt/data/native_cognition_119_results.json','w').write(json.dumps(result,indent=2))
