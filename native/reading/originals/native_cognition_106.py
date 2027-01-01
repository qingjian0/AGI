import torch, numpy as np, time
import torch.nn.functional as F
from torch import nn
import native_cognition_103 as base
base.N=32
class Residual(base.Model):
 def forward(self,p,s,k,steps):
  keys=self.key(self.emb.weight); vals=self.val(self.emb(p)); h=self.emb(s); logits=[]
  for j in range(steps):
   a=(self.q(h)@keys.T/base.D**.5).softmax(-1); r=torch.bmm(a[:,None],vals).squeeze(1); h=r+.1*self.update(r,h); logits.append(self.out(h))
  z=torch.stack(logits,1); return z[torch.arange(len(s)),k-1],None

def run():
 t=time.time()
 for mode in ['fixed','adaptive','residual_adaptive']:
  rows=[]
  for seed in range(5):
   torch.manual_seed(seed); g=torch.Generator().manual_seed(100+seed); vg=torch.Generator().manual_seed(500+seed); m=(Residual if mode.startswith('residual') else base.Model)('shared'); opt=torch.optim.AdamW(m.parameters(),lr=.003); level=1; switches=[]; checks=[]
   for i in range(300):
    if i%25==0:
     with torch.no_grad():
      p,s,k,y=base.batch(128,level,level,vg); z,_=m(p,s,k,3); score=(z.argmax(1)==y).float().mean().item(); checks.append(round(score,3))
     if mode!='fixed':
      if score>=.9 and level<3: level+=1; switches.append((i,level))
      elif score<.5 and level>1: level-=1; switches.append((i,level))
    hi=(1 if i<100 else 3) if mode=='fixed' else level
    p,s,k,y=base.batch(64,1,hi,g); z,_=m(p,s,k,3); loss=F.cross_entropy(z,y); opt.zero_grad(); loss.backward(); opt.step()
   acc=[]
   with torch.no_grad():
    for hop in [1,3,8,16,32,64]:
     p,s,k,y=base.batch(512,hop,hop,torch.Generator().manual_seed(999+hop)); z,_=m(p,s,k,hop); acc.append(100*(z.argmax(1)==y).float().mean().item())
   rows.append(acc); print(mode,seed,np.round(acc,2),'switches',switches,'checks',checks,'params',sum(x.numel() for x in m.parameters()),flush=True)
  a=np.array(rows); print('mean',mode,np.round(a.mean(0),2),'64hop>=99%',sum(a[:,-1]>=99),flush=True)
 print('seconds',time.time()-t,flush=True)
if __name__=='__main__':run()
