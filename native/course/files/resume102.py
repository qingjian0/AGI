from native_cognition_102 import *
for kind,seeds in [('mem',[4]),('transformer',range(5))]:
 for seed in seeds:
  torch.manual_seed(seed); model=Model(kind); opt=torch.optim.AdamW(model.parameters(),lr=.003)
  for step in range(600):
   torch.manual_seed(100000*seed+step+100); x,y=batch(64,2+(step//3)%3,step%3); loss=F.cross_entropy(model(x),y); opt.zero_grad(); loss.backward(); opt.step()
  scores=[]
  with torch.no_grad():
   for t in range(3):
    for n in [4,8]:
     torch.manual_seed(9000+seed*10+t); x,y=batch(1024,n,t); scores.append(100*(model(x).argmax(1)==y).float().mean().item())
  print(kind,seed,np.round(scores,3),flush=True)
 print(kind,'params',sum(p.numel() for p in model.parameters()),flush=True)
