import numpy as np, json, time
start=time.time(); rng=np.random.default_rng(125)
X=np.array([[int(c) for c in f'{i:04b}'] for i in range(16)],dtype=np.int8)
H=np.array([((X@np.array([(j>>k)&1 for k in range(4)],dtype=np.int8)+(j>>4))%2) for j in range(32)],dtype=np.int8)
cost=1+(X.sum(axis=1)>=2).astype(int)
BUDGET=10; N=300; SEEDS=5
out={}
for noise in (0.0,0.1):
 for strategy in ('random','information','cost_aware'):
  exact=[]; predictions=[]; spent=[]; observations=[]
  for seed in range(SEEDS):
   r=np.random.default_rng(125+seed*113)
   for _ in range(N):
    truth=int(r.integers(32)); logp=np.zeros(32); remaining=BUDGET; used=set(); nobs=0
    while True:
     available=[i for i in range(16) if i not in used and cost[i]<=remaining]
     if not available:break
     p=np.exp(logp-logp.max());p/=p.sum()
     if strategy=='random': idx=int(r.choice(available))
     else:
      vals=[]
      for i in available:
       q=float(p@H[:,i]); entropy=-(q*np.log(q+1e-15)+(1-q)*np.log(1-q+1e-15))
       vals.append(entropy/(cost[i] if strategy=='cost_aware' else 1))
      idx=available[int(np.argmax(vals))]
     y=int(H[truth,idx]); y^=int(r.random()<noise)
     eps=max(noise,0.001)
     logp+=np.where(H[:,idx]==y,np.log(1-eps),np.log(eps))
     used.add(idx);remaining-=int(cost[idx]);nobs+=1
    pred=int(np.argmax(logp));exact.append(int(pred==truth));predictions.append(float(np.mean(H[pred]==H[truth])));spent.append(BUDGET-remaining);observations.append(nobs)
  out[f'{strategy}_noise_{noise}']={'exact_percent':round(100*np.mean(exact),2),'truth_table_accuracy_percent':round(100*np.mean(predictions),2),'mean_cost':round(float(np.mean(spent)),2),'mean_observations':round(float(np.mean(observations)),2),'tasks':len(exact)}
result={'experiment':'125 cost-aware active evidence acquisition','hypotheses':32,'inputs':16,'cost_definition':'1 if fewer than 2 active bits, else 2','budget':BUDGET,'seeds':SEEDS,'tasks_per_seed':N,'note':'Finite prespecified hypothesis class; Bayesian scoring with known noise; no neural training.','results':out,'elapsed_seconds':round(time.time()-start,2)}
with open('/mnt/data/native_cognition_125_results.json','w') as f:json.dump(result,f,indent=2)
print(json.dumps(result,indent=2))
