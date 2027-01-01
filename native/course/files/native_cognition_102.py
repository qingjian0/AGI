import torch, time, numpy as np
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(1)
# 8 symbols, binary relations; task 0 recall, 1 XOR of two bindings, 2 affine Boolean rule.
def batch(b,n,t):
    k=torch.rand(b,8).argsort(1)[:,:n]; v=torch.randint(2,(b,n)); q=torch.rand(b,n).argsort(1)[:,:2]; x=torch.zeros(b,n+1,21)
    if t==2:
        a=torch.randint(2,(b,)); c=torch.randint(2,(b,)); v=(a[:,None]*(k%2))^c[:,None]
    x[:,:n,:8]=F.one_hot(k,8); x[:,:n,8:10]=F.one_hot(v,2); x[:,:,18+t]=1
    if t==2:
        z=torch.randint(8,(b,)); y=(a*(z%2))^c; x[:,-1,:8]=F.one_hot(z,8)
    else:
        z=k.gather(1,q[:,:1]).squeeze(1); y=v.gather(1,q[:,:1]).squeeze(1); x[:,-1,:8]=F.one_hot(z,8)
        if t==1:
            x[:,-1,10:18]=F.one_hot(k.gather(1,q[:,1:2]).squeeze(1),8); y=y^v.gather(1,q[:,1:2]).squeeze(1)
    return x,y
class Model(nn.Module):
    def __init__(self,kind):
        super().__init__(); self.kind=kind; d={'gru':36,'mem':30,'transformer':32}[kind]; self.d=d; self.enc=nn.Linear(21,d); self.out=nn.Linear(d,2)
        if kind=='transformer':
            self.pos=nn.Parameter(torch.randn(9,d)*.02); self.net=nn.TransformerEncoder(nn.TransformerEncoderLayer(d,4,64,dropout=0,batch_first=True),1)
        else:
            self.cell=nn.GRUCell(d+(16 if kind=='mem' else 0),d)
            if kind=='mem': self.key=nn.Linear(d,8); self.key2=nn.Linear(d,8); self.val=nn.Linear(d,8); self.gate=nn.Linear(d,1)
    def forward(self,x):
        z=self.enc(x).tanh()
        if self.kind=='transformer': return self.out(self.net(z+self.pos[:z.shape[1]])[:,-1])
        h=z.new_zeros(len(z),self.d); m=z.new_zeros(len(z),8,8)
        for a in z.unbind(1):
            if self.kind=='mem':
                k=F.normalize(self.key(a),dim=-1); k2=F.normalize(self.key2(a),dim=-1); r=(k[:,None,:]@m).squeeze(1); r2=(k2[:,None,:]@m).squeeze(1); h=self.cell(torch.cat([a,r,r2],-1),h); m=m+self.gate(a).sigmoid()[:,:,None]*k[:,:,None]*(self.val(a)-r)[:,None,:]
            else: h=self.cell(a,h)
        return self.out(h)
if __name__=='__main__':
    start=time.time()
    for kind in ['gru','mem','transformer']:
        rows=[]
        for seed in range(5):
            torch.manual_seed(seed); model=Model(kind); opt=torch.optim.AdamW(model.parameters(),lr=.003); gen=torch.Generator().manual_seed(500+seed)
            for step in range(600):
                # same data stream across architectures
                torch.manual_seed(100000*seed+step+100); x,y=batch(64,2+(step//3)%3,step%3); loss=F.cross_entropy(model(x),y); opt.zero_grad(); loss.backward(); opt.step()
            scores=[]
            with torch.no_grad():
                for t in range(3):
                    for n in [4,8]:
                        torch.manual_seed(9000+seed*10+t); x,y=batch(1024,n,t); scores.append(100*(model(x).argmax(1)==y).float().mean().item())
            rows.append(scores); print(kind,seed,np.round(scores,3),flush=True)
        print(kind,'params',sum(p.numel() for p in model.parameters()),'mean',np.round(np.mean(rows,0),3),'sd',np.round(np.std(rows,0,ddof=1),3),flush=True)
    print('seconds',time.time()-start,flush=True)
