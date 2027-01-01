import time, torch, numpy as np
import torch.nn.functional as F
import native_cognition_103 as base

def run():
 t=time.time(); base.N=32; results={}
 for mode in ['direct','fixed','adaptive']:
  rows=[]
  for seed in range(5):
   torch.manual_seed(seed); g=torch.Generator().manual_seed(100+seed); vg=torch.Generator().manual_seed(500+seed); m=base.Model('shared'); opt=torch.optim.AdamW(m.parameters(),lr=.003); level=1; switches=[]
   for i in range(300):
    if mode=='adaptive' and i%25==0:
     with torch.no_grad():
      p,s,k,y=base.batch(128,level,level,vg); z,_=m(p,s,k,3); score=(z.argmax(1)==y).float().mean().item()
     if score>=.9 and level<3: level+=1; switches.append(i)
    hi=3 if mode=='direct' else (1 if i<100 else 3) if mode=='fixed' else level
    p,s,k,y=base.batch(64,1,hi,g); z,_=m(p,s,k,3); loss=F.cross_entropy(z,y); opt.zero_grad(); loss.backward(); opt.step()
   acc=[]
   with torch.no_grad():
    for hop in [1,3,8,16,32,64]:
     p,s,k,y=base.batch(512,hop,hop,torch.Generator().manual_seed(999+hop)); z,_=m(p,s,k,hop); acc.append(100*(z.argmax(1)==y).float().mean().item())
   rows.append(acc); print(mode,seed,np.round(acc,2),'switches',switches,flush=True)
  results[mode]=np.array(rows); print('mean',mode,np.round(results[mode].mean(0),2),'64hop>=99%',sum(results[mode][:,-1]>=99),flush=True)
 print('seconds',time.time()-t,flush=True)
if __name__=='__main__': run()
