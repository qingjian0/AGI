import torch, time
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(1)
K=16; V=16; D=32

def batch(b,n):
    keys=torch.rand(b,K).argsort(1)[:,:n]; vals=torch.randint(V,(b,n)); idx=torch.randint(n,(b,1)); q=keys.gather(1,idx)
    x=torch.cat([torch.cat([F.one_hot(keys,K),F.one_hot(vals,V),torch.zeros(b,n,1)],-1),torch.cat([F.one_hot(q,K),torch.zeros(b,1,V),torch.ones(b,1,1)],-1)],1).float()
    return x,vals.gather(1,idx).squeeze(1)
class Model(nn.Module):
    def __init__(self,kind):
        super().__init__(); self.kind=kind; self.enc=nn.Linear(K+V+1,D); self.out=nn.Linear(D,V)
        if kind=='T':
            self.pos=nn.Parameter(torch.randn(17,D)*.02); self.core=nn.TransformerEncoderLayer(D,4,64,dropout=0,batch_first=True)
        else:
            self.core=nn.GRU(D,D,batch_first=True)
            if kind=='M': self.key=nn.Linear(K,D,bias=False); self.val=nn.Linear(V,D,bias=False); self.mix=nn.Linear(2*D,D)
    def forward(self,x):
        h=self.enc(x)
        if self.kind=='T': h=self.core(h+self.pos[:h.size(1)])[:,-1]
        else:
            h=self.core(h)[0][:,-1]
            if self.kind=='M':
                k=F.normalize(self.key(x[:,:,:K]),dim=-1); v=self.val(x[:,:,K:K+V]); m=x.new_zeros(x.size(0),D,D)
                for i in range(x.size(1)-1):
                    a=k[:,i]; e=v[:,i]-torch.bmm(a[:,None],m).squeeze(1); m=m+a[:,:,None]*e[:,None,:]
                r=torch.bmm(k[:,-1,None],m).squeeze(1); h=self.mix(torch.cat([h,r],-1))
        return self.out(h)
if __name__=='__main__':
 for seed in [1,2,3]:
  for kind in ['T','G','M']:
   torch.manual_seed(seed); model=Model(kind); opt=torch.optim.AdamW(model.parameters(),lr=.003); start=time.perf_counter(); gen=torch.get_rng_state(); torch.manual_seed(100+seed)
   for step in range(300):
    x,y=batch(64,4); loss=F.cross_entropy(model(x),y); opt.zero_grad(); loss.backward(); opt.step()
   elapsed=time.perf_counter()-start; torch.manual_seed(900+seed); scores=[]
   with torch.no_grad():
    for n in [4,8,16]:
     x,y=batch(2048,n); scores.append(round((model(x).argmax(1)==y).float().mean().item()*100,2))
   print(seed,kind,sum(p.numel() for p in model.parameters()),round(elapsed,2),scores,flush=True)
