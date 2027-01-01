import torch
from torch import nn
import numpy as np
import time

torch.set_num_threads(1)
# Each episode: random key-value bindings, then a query. Values binary.
def batch(b,n):
    keys=torch.rand(b,8).argsort(1)[:,:n]; vals=torch.randint(0,2,(b,n)); q=torch.randint(n,(b,1)); target=vals.gather(1,q).squeeze(1)
    x=torch.zeros(b,n+1,11); x[:,:n,:8]=torch.nn.functional.one_hot(keys,8); x[:,:n,8:10]=torch.nn.functional.one_hot(vals,2); x[:,n,:8]=torch.nn.functional.one_hot(keys.gather(1,q).squeeze(1),8); x[:,n,10]=1
    return x,target
class Model(nn.Module):
    def __init__(self,mem):
        super().__init__(); self.mem=mem; d=32 if mem else 37; self.d=d
        self.enc=nn.Linear(11,d); self.cell=nn.GRUCell(d+(8 if mem else 0),d); self.out=nn.Linear(d,2)
        if mem: self.key=nn.Linear(d,8); self.val=nn.Linear(d,8); self.gate=nn.Linear(d,1)
    def forward(self,x):
        h=x.new_zeros(x.shape[0],self.d); m=x.new_zeros(x.shape[0],8,8)
        for a in x.unbind(1):
            z=torch.tanh(self.enc(a))
            if self.mem:
                k=torch.nn.functional.normalize(self.key(z),dim=-1); r=torch.bmm(k[:,None,:],m).squeeze(1); h=self.cell(torch.cat([z,r],-1),h); v=self.val(z); g=self.gate(z).sigmoid(); m=m+g[:,:,None]*k[:,:,None]*(v-r)[:,None,:]
            else: h=self.cell(z,h)
        return self.out(h)
if __name__=='__main__':
    start=time.time(); results={}
    for mem in [False,True]:
        rows=[]
        for seed in range(5):
            torch.manual_seed(seed); model=Model(mem); opt=torch.optim.AdamW(model.parameters(),lr=.003)
            for step in range(500):
                x,y=batch(64,1+step%4); loss=nn.functional.cross_entropy(model(x),y); opt.zero_grad(); loss.backward(); opt.step()
            torch.manual_seed(1000+seed); scores=[]
            with torch.no_grad():
                for n in [1,4,6,8]:
                    x,y=batch(2048,n); scores.append((model(x).argmax(1)==y).float().mean().item()*100)
            rows.append(scores); print(mem,seed,scores,flush=True)
        print('params',mem,sum(p.numel() for p in model.parameters()),'mean',np.mean(rows,0),'sd',np.std(rows,0,ddof=1),flush=True)
    print('seconds',time.time()-start)
