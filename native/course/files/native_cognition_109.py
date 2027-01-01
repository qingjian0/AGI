import torch, json, time
from torch import nn
torch.set_num_threads(1)
# Hidden affine Boolean rule y = x @ A + b (mod 2); no A,b supplied to models.
d=4; n=12; B=64; steps=600

def data(g,b,ood=False):
    A=torch.randint(0,2,(b,d,d),generator=g).float(); bias=torch.randint(0,2,(b,1,d),generator=g).float()
    # train sparse columns; OOD dense columns
    while True:
        bad=(A.sum(1)>2) if not ood else (A.sum(1)<3)
        if not bad.any(): break
        A=torch.where(bad[:,None,:],torch.randint(0,2,A.shape,generator=g).float(),A)
    x=torch.randint(0,2,(b,n+1,d),generator=g).float(); y=(x@A+bias)%2
    return x[:,:n],y[:,:n],x[:,n],y[:,n]
class Direct(nn.Module):
    def __init__(self):
        super().__init__(); self.enc=nn.Sequential(nn.Linear(8,64),nn.ReLU(),nn.Linear(64,64)); self.out=nn.Sequential(nn.Linear(68,64),nn.ReLU(),nn.Linear(64,4))
    def forward(self,x,y,q): return self.out(torch.cat([self.enc(torch.cat([x,y],-1)).mean(1),q],-1))
class Structured(nn.Module):
    def __init__(self):
        super().__init__(); self.enc=nn.Sequential(nn.Linear(8,64),nn.ReLU(),nn.Linear(64,64)); self.out=nn.Sequential(nn.Linear(64,64),nn.ReLU(),nn.Linear(64,20))
    def forward(self,x,y,q):
        p=torch.sigmoid(self.out(self.enc(torch.cat([x,y],-1)).mean(1))).reshape(-1,5,4)
        # expected parity under independent coefficient probabilities
        q=torch.cat([q,torch.ones_like(q[:,:1])],1)
        prob=(1-(1-2*p*q[:,:,None]).prod(1))/2
        return torch.logit(prob.clamp(1e-6,1-1e-6))
# exact Bayesian enumeration of all 32 affine rules per output bit, uniform prior
rules=((torch.arange(32)[:,None]>>torch.arange(5))&1).float()
def exact(x,y,q):
    x=torch.cat([x,torch.ones_like(x[:,:,:1])],-1); q=torch.cat([q,torch.ones_like(q[:,:1])],-1)
    match=((x@rules.T)%2)[:,:,:,None]==y[:,:,None,:]; w=match.all(1).float(); p=(((q@rules.T)%2)[:,:,None]*w).sum(1)/w.sum(1).clamp_min(1)
    return torch.logit(p.clamp(1e-6,1-1e-6))
def evaluate(m,ood):
    g=torch.Generator().manual_seed(987+ood); x,y,q,t=data(g,2048,ood)
    with torch.no_grad(): pred=m(x,y,q)>0
    return [float((pred==t).float().mean()),float((pred==t).all(1).float().mean())]
if __name__=='__main__':
    start=time.time(); rows=[]
    for seed in range(5):
        for cls in [Direct,Structured]:
            torch.manual_seed(seed); m=cls(); g=torch.Generator().manual_seed(seed+100); opt=torch.optim.AdamW(m.parameters(),lr=.003)
            row=dict(seed=seed,model=cls.__name__,params=sum(p.numel() for p in m.parameters()),zero=[evaluate(m,o) for o in [False,True]])
            for i in range(steps):
                x,y,q,t=data(g,B); loss=nn.functional.binary_cross_entropy_with_logits(m(x,y,q),t); opt.zero_grad(); loss.backward(); opt.step()
            row['trained']=[evaluate(m,o) for o in [False,True]]; rows.append(row); print(row,flush=True)
    result=dict(rows=rows,exact=[evaluate(exact,o) for o in [False,True]],seconds=time.time()-start)
    with open('/mnt/data/native_cognition_109_results.json','w') as f: json.dump(result,f,indent=2)
