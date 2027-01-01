
import numpy as np,json,time
from pathlib import Path
start=time.time()
# Six tasks share a small network, task identity is an input.
X=np.array([[int(i>>j&1) for j in range(4)] for i in range(16)],dtype=float)
def dataset(seed):
    r=np.random.default_rng(seed)
    # distinct Boolean tasks: xor, and, or, majority, parity, composite
    y=np.stack([(X[:,0]!=X[:,1]),(X[:,0]*X[:,1]),((X[:,0]+X[:,2])>0),
        ((X[:,:3].sum(axis=1))>=2),((X[:,0]+X[:,1]+X[:,2])%2),
        np.logical_xor(X[:,0]*X[:,1],X[:,2])],axis=0).astype(float)
    # Task id input. Permute variables by seed to test repeatability.
    perm=r.permutation(4); xx=X[:,perm]
    inp=np.concatenate([np.tile(xx,(6,1)),np.repeat(np.eye(6),16,axis=0)],axis=1)
    return inp.reshape(6,16,10),y
def init(seed):
    r=np.random.default_rng(seed)
    return [r.normal(0,.25,(10,24)),np.zeros(24),r.normal(0,.25,(24,1)),np.zeros(1)]
def grads(p,x,y):
    w,b,v,c=p
    h=np.tanh(x@w+b); z=h@v+c; prob=1/(1+np.exp(-np.clip(z,-30,30)))
    dz=(prob[:,0]-y)[:,None]/len(y)
    return [x.T@(dz@v.T*(1-h*h)),(dz@v.T*(1-h*h)).sum(0),h.T@dz,dz.sum(0)]
def flat(g):return np.concatenate([z.ravel() for z in g])
def update(p,x,y,lr=.18):
    g=grads(p,x,y)
    for a,d in zip(p,g):a-=lr*np.clip(d,-2,2)
def predict(p,x):
    w,b,v,c=p
    return ((np.tanh(x@w+b)@v+c)[:,0]>0).astype(float)
def run(seed,mode):
    inp,y=dataset(seed);p=init(seed+200)
    rng=np.random.default_rng(seed+500)
    memory=[]; history=[]; risk_hit=[]
    for t in range(6):
        x=inp[t];target=y[t]
        # equal update count: 220 SGD updates per task; replay uses 50% batch
        for step in range(220):
            ids=rng.integers(0,16,8)
            if memory and step%2==0:
                ids_m=rng.integers(0,len(memory),8)
                xm=np.array([memory[j][0] for j in ids_m]);ym=np.array([memory[j][1] for j in ids_m])
                update(p,np.concatenate([x[ids],xm]),np.concatenate([target[ids],ym]))
            else:update(p,x[ids],target[ids])
        # Select 12 examples from all tasks observed, with fair shared memory cap.
        pool=[(inp[k,i],y[k,i],k,i) for k in range(t+1) for i in range(16)]
        if mode=='random':
            ids=rng.choice(len(pool),min(12,len(pool)),replace=False)
        elif mode=='error':
            err=np.array([abs(predict(p,a[None,:])[0]-b) for a,b,_,_ in pool])
            ids=np.argsort(-err+rng.random(len(pool))*1e-3)[:12]
        elif mode=='interference':
            # Estimate loss increase under a future update on current task.
            # A first-order proxy - grad(old) dot grad(new); no future data access.
            gnew=flat(grads(p,x,target))
            scores=[]
            for a,b,_,_ in pool:
                gold=flat(grads(p,a[None,:],np.array([b])))
                scores.append(-np.dot(gold,gnew)/(np.linalg.norm(gold)*np.linalg.norm(gnew)+1e-9))
            ids=np.argsort(-np.array(scores)+rng.random(len(pool))*1e-3)[:12]
        memory=[pool[j] for j in ids]
        accur=[float(np.mean(predict(p,inp[k])==y[k])) for k in range(t+1)]
        history.append(accur)
    final=np.array(history[-1]);peak=np.array([max(history[j][k] for j in range(k,6)) for k in range(6)])
    return {'final_accuracy':float(final.mean()),'old_accuracy':float(final[:5].mean()),
            'forgetting':float(np.mean(np.maximum(0,peak[:5]-final[:5]))),
            'history':history}
results={}
for mode in ['random','error','interference']:
    rs=[run(s,mode) for s in range(5)]
    results[mode]={'mean_final_accuracy':float(np.mean([x['final_accuracy'] for x in rs])),
                   'mean_old_accuracy':float(np.mean([x['old_accuracy'] for x in rs])),
                   'mean_forgetting':float(np.mean([x['forgetting'] for x in rs])),
                   'seeds':rs}
data={'lesson':134,'experiment':'fixed-memory replay selection using estimated gradient interference',
      'seeds':5,'tasks':6,'memory_capacity':12,'updates_per_task':220,
      'methods':results,'runtime_seconds':round(time.time()-start,2),
      'limitations':['task ID supplied','gradient interference measured against current task, not future tasks',
                     'memory-selection computation not equal across methods',
                     'small synthetic Boolean tasks']}
Path('/mnt/data/native_cognition_134_results.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
print(json.dumps({k:{q:round(v[q],4) for q in ['mean_final_accuracy','mean_old_accuracy','mean_forgetting']} for k,v in results.items()},indent=2))
print('runtime',data['runtime_seconds'])
