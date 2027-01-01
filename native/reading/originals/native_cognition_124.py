import numpy as np,json,time
start=time.time(); rng=np.random.default_rng(124)
# 4 input bits; 8 polynomial basis functions, 256 distinct Boolean rules.
X=((np.arange(16)[:,None]>>np.arange(4))&1).astype(np.uint8)
terms=np.stack([np.ones(16,dtype=np.uint8),*list(X.T),X[:,0]&X[:,1],X[:,1]&X[:,2],X[:,2]&X[:,3]],axis=1)
coeff=((np.arange(256)[:,None]>>np.arange(8))&1).astype(np.uint8)
truth=(coeff@terms.T)%2
# Each task has a rule, initial 4 distinct observations, then 4 acquisitions.
# Active selection: maximize split of consistent hypotheses, oracle: select counterexample to current MAP when possible.
res={}; seeds=5; tasks_per_seed=500
for noise in (0.,.05):
 for method in ('random','active','oracle'):
  exact=[]; unseen=[]; calls=[]
  for seed in range(seeds):
   r=np.random.default_rng(12400+seed)
   for t in range(tasks_per_seed):
    target=int(r.integers(256)); observed=r.choice(16,4,replace=False).tolist(); labels={i:int(truth[target,i]^(r.random()<noise)) for i in observed}
    for step in range(4):
     obs=np.array(observed); yy=np.array([labels[i] for i in observed]); errors=(truth[:,obs]!=yy).sum(axis=1)
     best=np.flatnonzero(errors==errors.min())
     remaining=np.array([i for i in range(16) if i not in labels]);
     if method=='random': pick=int(r.choice(remaining))
     elif method=='active':
      # balance candidate predictions (minimum possible split)
      probs=truth[np.ix_(best,remaining)].mean(axis=0)
      pick=int(remaining[np.argmax(probs*(1-probs))])
     else:
      pred=truth[int(best[0]),remaining]; wrong=remaining[pred!=truth[target,remaining]]
      pick=int(r.choice(wrong if len(wrong) else remaining))
     observed.append(pick);labels[pick]=int(truth[target,pick]^(r.random()<noise))
    obs=np.array(observed); yy=np.array([labels[i] for i in observed]); errors=(truth[:,obs]!=yy).sum(axis=1)
    best=np.flatnonzero(errors==errors.min()); candidate=int(best[0]); remain=np.array([i for i in range(16) if i not in labels])
    exact.append(bool(np.array_equal(truth[candidate],truth[target])))
    unseen.append(float(np.mean(truth[candidate,remain]==truth[target,remain])))
  res[f'{method}_noise_{noise}']={'full_rule_accuracy':round(float(np.mean(exact)),4),'unseen_accuracy':round(float(np.mean(unseen)),4),'tasks':len(exact)}
result={'lesson':124,'description':'symbolic active acquisition, no neural training','seeds':seeds,'tasks_per_seed':tasks_per_seed,'initial_observations':4,'additional_observations':4,'candidate_rules':256,'elapsed_seconds':round(time.time()-start,2),'results':res}
with open('/mnt/data/native_cognition_124_results.json','w') as f:json.dump(result,f,indent=2)
print(json.dumps(result,indent=2))
