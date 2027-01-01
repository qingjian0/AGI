"""Train a scalar memory gate on simulated labeled streams. Python + NumPy."""
import numpy as np,json
def sigmoid(z): return 1/(1+np.exp(-np.clip(z,-30,30)))
def stream(r,p,e,n=256,t=64):
    y=r.choice([-1.,1.],n)
    xs=[];ys=[]
    for _ in range(t):
        y=y*np.where(r.random(n)<p,-1,1)
        ys.append(y.copy());xs.append(y*np.where(r.random(n)<e,-1,1))
    return np.array(xs),np.array(ys)
def run(x,y,w,learn=False):
    m=np.zeros(x.shape[1]); d=np.zeros((len(m),len(w)))
    losses=[];acc=[];gates=[];grad=[]
    for z,target in zip(x,y):
        # Predict before observing current sample.
        logits=4*m
        prob=sigmoid(target*logits)
        losses.append(-np.log(prob).mean())
        acc.append((np.where(m>=0,1,-1)==target).mean())
        grad.append(((sigmoid(logits)-(target>0))*4)@d/len(m))
        f=np.column_stack([np.ones(len(m)),abs(m),m*z,m*z*abs(m)])
        g=sigmoid(f@w)
        # Exact forward sensitivity of the recurrent state.
        dg=g[:,None]*(1-g[:,None])*(f+(w[1]*np.sign(m)+w[2]*z+
            w[3]*2*abs(m)*z)[:,None]*d)
        d=(1-g[:,None])*d+dg*(z-m)[:,None]
        m=(1-g)*m+g*z
        gates.append(g.mean())
    return np.mean(losses),np.mean(acc),np.mean(gates),np.mean(grad,axis=0)
def train(seed):
    r=np.random.default_rng(seed);w=np.array([0.,0.,0.,0.])
    for t in range(500):
        p=r.choice([.01,.05,.2]);e=r.choice([.1,.2,.3])
        x,y=stream(r,p,e,128,32)
        w-=.04*run(x,y,w)[3]
    return w
def evaluate(seed):
    w=train(seed);r=np.random.default_rng(seed+1000);out={}
    for p in [0,.03,.12,.35,.5]:
        for e in [.1,.3]:
            x,y=stream(r,p,e,1024,128)
            out[f'{p}/{e}']={name:list(map(float,run(x,y,v)[:3])) for name,v in
                 [('learned',w),('fixed_slow',np.array([-2.,0,0,0])),
                  ('fixed_fast',np.array([2.,0,0,0]))]}
    return w.tolist(),out
if __name__=='__main__':
    rows=[evaluate(i) for i in range(5)]
    mean={k:{m:np.mean([r[1][k][m] for r in rows],0).tolist() for m in rows[0][1][k]} for k in rows[0][1]}
    with open('native_cognition_165_results.json','w') as f:
        json.dump(dict(columns=['log_loss','accuracy','mean_gate'],mean=mean,raw=rows),f,indent=2)
    print('weights',np.round(np.mean([r[0] for r in rows],0),3))
    for k,v in mean.items(): print(k,{m:round(a[1],4) for m,a in v.items()})
