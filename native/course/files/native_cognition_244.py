"""NumPy. Requires native_cognition_233_model.npz. Frozen seed-0 Tanh world."""
import os,json
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
r=np.random.default_rng(23200)
M=r.normal(0,.5,(4,128));N=r.normal(0,.14,(12,128))
U=r.normal(0,.16,(6,4));V=r.normal(0,.25,(6,4))
A=np.r_[np.eye(6),-np.eye(6)]
U=A@U;V=A@V
P=np.load('native_cognition_233_model.npz')
E=P['encoder'];D=P['probe'];B=A@P['action'];G=(A@P['gate']).reshape(12,8,8)
radius=.18
def env(z):
    return .97*z[...,None,:]+U+V*np.tanh(np.roll(z,1,axis=-1))[...,None,:]
def dist(z,g):return np.linalg.norm(z-g,axis=-1)
def advance(h):
    return .97*h[...,None,:]+B+np.einsum('...i,aij->...aj',np.tanh(h),G)
def feat(h,g,t):
    return np.c_[h@D,2*(g-h@D),np.full(len(h),t-2.5)]
def net(x,p):
    W,b,V,c,L,d=p
    a=np.maximum(x@W+b,0);h=np.maximum(a@V+c,0)
    return a,h,h@L+d
# Also requires native_cognition_235_weights.npz. All interventions simulated.
w=np.load('native_cognition_235_weights.npz')
models=[[w[f'p{i}_{j}'] for j in range(6)] for i in range(3,6)]
names=['act','think','observe','recall','experiment','help']
cost=np.array([0,.045,.055,.025,.065,.30])
def block(seed,mode):
    r=np.random.default_rng(seed);n=64;i=np.arange(n)
    z=r.normal(0,.75,(n,4));g=z
    for _ in range(3):g=env(g)[i,r.integers(12,size=n)]
    sigma,risk,freshness=[np.full(n,v) for v in mode]
    reverse=r.random(n)<risk
    good=r.random(n)<freshness
    def sense(state,sd):
        return (np.tanh(state@M+r.normal(size=(n,12))@N)+r.normal(size=(n,128))*.06)@E+r.normal(size=(n,4))*np.asarray(sd).reshape(-1,1)@np.linalg.pinv(D)
    h=sense(z,sigma)
    archived=sense(np.where(good[:,None],z,r.normal(0,.75,z.shape)),.02)
    def plan(state,deep=False):
        q=np.stack([net(feat(state,g,3),p)[2] for p in models])
        order=q.mean(0).argsort(1)[:,:12 if deep else 1]
        H=advance(state)[i[:,None],order]
        err=dist(advance(advance(H))@D,g[:,None,None,None]).reshape(n,-1)
        j=err.argmin(1)
        v=np.sort(q.mean(0),1)
        features=np.c_[sigma,risk,freshness,err[i,j],v[:,0],v[:,1]-v[:,0],q.std(0).mean(1),dist(state@D,g),np.linalg.norm(state,axis=1)]
        return np.c_[order[i,j//144],j//12%12,j%12],features
    def hit(path,flip=False):
        s=z
        for a in path.T:s=env(s)[i,(a+6*(reverse^flip))%12]
        return dist(s,g)<=radius
    path,F=plan(h)
    # Independent resettable test rig: execute one signed command and measure response.
    idx=np.argmax(np.linalg.norm(U[:6],axis=1))
    signal=U[idx]*(1-2*reverse[:,None])+r.normal(0,.18,(n,4))
    flip=signal@U[idx]<0
    obs=(h+sense(z,sigma)+sense(z,sigma))/3
    helper=sum(sense(z,.01) for _ in range(4))/4
    Y=np.stack([hit(path),hit(plan(h,True)[0]),hit(plan(obs)[0]),hit(plan(archived)[0]),hit(path,flip),hit(plan(helper,True)[0],flip)],1)
    return Y.astype(float)

# Each stream has six 192-task phases. Learner sees only selected reward.
modes=[(.02,.02,.15),(.4,.02,.95),(.4,.48,.15)]
def stream(s):
    rng=np.random.default_rng(238+s)
    while True:
        order=rng.permutation([0,1,2]*2)
        if np.all(np.diff(order)):break
    return np.vstack([block(238000+s*100+j,modes[k]) for j,k in enumerate(order.repeat(3))])

def data():
    y=np.stack([stream(i) for i in range(16)])
    clean=np.stack([np.vstack([block(640000+20*i+j,(.02,.02,.95)) for j in range(18)]) for i in range(16)])
    return dict(ordered=y,clean=clean)

def decide(p,q,b,alt,fee,depth,price):
    """Two hypotheses. Stop and exploit for 24 rounds, or buy another sample.
    b = posterior for changed reliability. alt is the best other net payoff.
    Approximate local horizon, not the simulator's phase length.
    """
    m=p+(q-p)*b
    stop=(24-depth)*np.maximum(alt,m-fee)
    if depth==6:return stop,np.zeros_like(b,bool)
    win=b*q/m
    lose=b*(1-q)/(1-m)
    v1=decide(p,q,win,alt,fee,depth+1,price)[0]
    v0=decide(p,q,lose,alt,fee,depth+1,price)[0]
    probe=m-fee-price+m*v1+(1-m)*v0
    return np.maximum(stop,probe),probe>stop+1e-10

def play(y,method,seed=780,records=None):
    n,t,k=y.shape
    rng=np.random.default_rng(seed)
    i=np.arange(n)
    w=np.zeros((n,k));l=w.copy()
    up=w.copy();down=w.copy()
    left=np.zeros(n,int);target=left.copy()
    ref=np.zeros(n);total=ref.copy();direction=ref.copy()
    hist=[]
    adaptive=method not in ('verify','evidence')
    log=[]
    window=np.zeros((n,80));state=np.zeros((n,48))
    depth=np.zeros(n,int)
    belief=np.full(n,.5)
    q1=belief.copy();alt=belief.copy()
    lengths=[]
    for j in range(t):
        a=(rng.beta(1+w,1+l)-cost[:k]).argmax(1)
        testing=left>0
        a[testing]=target[testing]
        r=y[i,j,a]
        token=np.eye(10)[2*a+(np.roll(r,1) if method.endswith('_shuffle') else r).astype(int)]
        window=np.c_[window[:,10:],token]
        state+=rates*(np.tanh(token@Win+state@Wh)-state)
        p=(1+w[i,a])/(2+w[i,a]+l[i,a])
        c=np.zeros(n,int) if method=='global' else a
        if method in ('global','local'):
            plus=r-p-.08;minus=p-r-.08
        else:
            def ll(q):
                return r*np.log(q/p)+(1-r)*np.log((1-q)/(1-p))
            plus=ll(p+.45*(1-p))
            minus=ll(.2*p)
        for z,d in [(up,plus),(down,minus)]:
            z[i,c]=np.where(testing,0,np.maximum(0,z[i,c]+d))
        alarm=np.maximum(up[i,c],down[i,c])>4
        reset=alarm.copy()
        if adaptive:
            reset[:]=False
            depth[testing]+=1
            m=ref+(q1-ref)*belief
            ix=testing
            belief[ix]*=np.where(r[ix]>0,q1[ix]/m[ix],(1-q1[ix])/(1-m[ix]))
            target[alarm]=a[alarm]
            ref[alarm]=p[alarm]
            q1[alarm]=np.where(up[i,c]>down[i,c],p+.45*(1-p),.2*p)[alarm]
            depth[alarm]=0
            belief[alarm]=.5
            other=(1+w)/(2+w+l)-cost[:k]
            other[i,a]=-np.inf
            alt[alarm]=other.max(1)[alarm]
            for d in np.unique(depth[testing|alarm]):
                ids=np.flatnonzero((testing|alarm)&(depth==d))
                if method=='value':
                    go=decide(ref[ids],q1[ids],belief[ids],alt[ids],cost[target[ids]],int(d),.02)[1]
                elif d==6:
                    go=np.zeros(len(ids),bool)
                else:
                    prob=ref+(q1-ref)*belief
                    x=np.c_[ref,q1,belief,alt,cost[target],depth/6,prob-cost[target]-alt,np.abs(belief-.5),np.log1p(w[i,a]+l[i,a]),np.eye(k)[target]][ids]
                    if method=='explore':
                        go=rng.random(len(ids))<.65
                        if j+12<t:log.append((ids,j,np.c_[x,window[ids],state[ids]],go))
                    else:
                        go=predict(np.c_[x,window[ids],state[ids]],method)>0
                left[ids]=go
                done=ids[~go]
                lengths.extend(depth[done].tolist())
                reset[done]=belief[done]>=.5
        if method in ('verify','short'):
            budget=6 if method=='verify' else 3
            total[testing]+=r[testing]
            left[testing]-=1
            reset=testing&(left==0)&((total/budget-ref)*direction>.12)
            target[alarm]=a[alarm]
            left[alarm]=budget
            ref[alarm]=p[alarm]
            direction[alarm]=np.where(up[i,c]>down[i,c],1,-1)[alarm]
            total[alarm]=0
        up[i[alarm],c[alarm]]=down[i[alarm],c[alarm]]=0
        mask=reset[:,None] & ((np.arange(k)==a[:,None]) | (method=='global'))
        w[mask]*=.05
        l[mask]*=.05
        w[i,a]+=r
        l[i,a]+=1-r
        hist.append(np.stack([r,r-cost[a],alarm,reset,testing,a],1))
    if records is not None:
        u=np.stack(hist,1)[:,:,1]
        for ids,j,x,go in log:
            records.append(np.c_[x,np.stack([hist[j+h][ids,0] for h in range(1,5)],1),go,u[ids,j+1],u[ids,j+1:j+13].mean(1)])
    return np.stack(hist,1),np.bincount(lengths,minlength=7).tolist()

def worlds(data):
    clean=data['clean'][:,:,:5]
    bad=clean.copy()
    fault=np.full(clean.shape[:2],-1)
    for i in range(len(clean)):
        for b in [1,3,5]:
            col=(3*i+b//2)%5
            sl=slice(192*b,192*(b+1))
            bad[i,sl,col]=0
            fault[i,sl]=col
    return dict(ordered=data['ordered'][:,:,:5],clean=clean,fault=bad),fault

gen=np.random.default_rng(243)
Win=gen.normal(0,.5,(10,48))
Wh=np.linalg.qr(gen.normal(size=(48,48)))[0]*.88
rates=np.repeat([.05,.25,1.],16)

def features(x,method):
    if method=='manual':return x[:,:14]
    if method=='actions':return x[:,14:94].reshape(len(x),40,2).sum(2)
    if method=='window':return x[:,14:94]
    if method=='recurrent':return x[:,94:]
    z=np.c_[x[:,14:],np.ones(len(x))]
    if method=="fusion":return np.c_[x[:,94:],z@P["future"]]
    return z@P['future']

def unroll(x,W,H,rate):
    states=[np.zeros((len(x),24))]
    for token in x.transpose(1,0,2):
        h=states[-1]
        states.append((1-rate)*h+rate*np.tanh(token@W+h@H))
    return states

def recurrent_fit(raw,R,m):
    rng=np.random.default_rng(244)
    X=raw[:,14:94].reshape(-1,8,10)
    rate=np.repeat([.1,.4,1.],8) if m=='multi' else np.ones(24)
    W=rng.normal(0,.2,(10,24))
    H=np.linalg.qr(rng.normal(size=(24,24)))[0]*.8
    V=rng.normal(0,.05,(24,7))
    b=np.zeros(7)
    target=np.c_[R[:,-1],R[:,-1],R[:,-7:-3],R[:,-7:-3].sum(1)==0]
    mask=np.ones_like(target)
    mask[:,:2]=np.eye(2)[R[:,-3].astype(int)]
    mask[:,2:]=.2 if m=='joint' else 0
    for _ in range(3000):
        i=rng.integers(len(X),size=128)
        x=X[i]
        h=unroll(x,W,H,rate)
        e=(h[-1]@V+b-target[i])*mask[i]/len(i)
        g=e@V.T
        dW=dH=0
        for j in reversed(range(8)):
            a=(h[j+1]-(1-rate)*h[j])/rate
            t=g*rate*(1-a*a)
            dW=dW+x[:,j].T@t
            dH=dH+h[j].T@t
            g=(1-rate)*g+t@H.T
        W-=.06*dW
        H-=.06*dH
        V-=.06*h[-1].T@e
        b-=.06*e.sum(0)
    for key,v in dict(W=W,H=H,V=V,b=b,rate=rate).items():P[m+key]=v

def predict(x,method):
    method=method.split('_')[0]
    if method=='stop':return np.zeros(len(x))
    if method in learned:
        W,H,V,b,rate=[P[method+k] for k in ['W','H','V','b','rate']]
        q=unroll(x[:,14:94].reshape(-1,8,10),W,H,rate)[-1]@V+b
        return q[:,1]-q[:,0]
    z=(features(x,method)-P[method+'mu'])/P[method+'sd']
    W,b,V,c=[P[method+i] for i in 'WbVc']
    q=np.tanh(z@W+b)@V+c
    return q[:,1]-q[:,0]

learned=['multi','trained','joint']
methods=['recurrent','forecast','fusion']+learned

def train(dataset):
    global P
    rows=[]
    for y in worlds(dataset)[0].values():
        for seed in range(10):play(y,'explore',900+seed,rows)
    R=np.vstack(rows)
    raw=R[:,:-7]
    Z=np.c_[raw[:,14:],np.ones(len(raw))]
    P=dict(Win=Win,Wh=Wh,rates=rates,future=np.linalg.solve(Z.T@Z+10*np.eye(Z.shape[1]),Z.T@R[:,-7:-3]))
    for method in methods[:3]:fit(features(raw,method),R,method)
    for method in learned:recurrent_fit(raw,R,method)
    np.savez('native_cognition_244_weights.npz',**P)
    return len(R)

def fit(x,R,method):
    a=R[:,-3].astype(int)
    mu=x.mean(0);sd=x.std(0)+1e-6
    z=(x-mu)/sd
    rng=np.random.default_rng(242)
    W=rng.normal(0,.15,(z.shape[1],24));b=np.zeros(24)
    V=rng.normal(0,.03,(24,2));c=np.full(2,R[:,-1].mean())
    for it in range(3000):
        idx=rng.integers(len(z),size=128)
        h=np.tanh(z[idx]@W+b)
        e=(h@V+c-R[idx,-1,None])*np.eye(2)[a[idx]]/128
        g=(e@V.T)*(1-h*h)
        W-=.06*z[idx].T@g
        b-=.06*g.sum(0)
        V-=.06*h.T@e
        c-=.06*e.sum(0)
    for key,val in dict(mu=mu,sd=sd,W=W,b=b,V=V,c=c).items():P[method+key]=val

def evaluate(dataset,count):
    global P
    P=dict(np.load('native_cognition_244_weights.npz'))
    result=dict(training_decisions=count)
    sets,fault=worlds(dataset)
    for label,y in sets.items():
        table=result[label]={}
        for method in ["stop"]+methods+[m+"_shuffle" for m in methods]:
            h,lengths=play(y,method)
            r,u,alarm,reset,testing,a=h.transpose(2,0,1)
            v=u.mean(1)
            if method=='stop':base=v
            if method in methods[:2] and os.path.exists('native_cognition_243_results.json'):
                with open('native_cognition_243_results.json') as f:assert np.allclose(v,json.load(f)[label][method]['per_stream'])
            d=v-base
            row=table[method]=dict(success=r.mean(),utility=v.mean(),verification_steps=testing.sum(1).mean(),delta_vs_stop=d.mean(),se=d.std(ddof=1)/4,per_stream=v.tolist(),depths=lengths)
            if label=='fault':
                correct=(fault==a)&(reset>0)
                row['hit']=int(correct.reshape(16,6,192).any(2).sum())
            print(label,method,np.round(list(row.values())[:5],4),row.get('hit',''))
    with open('native_cognition_244_results.json','w') as f:json.dump(result,f,indent=2)
if __name__=='__main__':
    count=train(data())
    test=dict(ordered=np.stack([stream(i) for i in range(100,116)]),clean=np.stack([np.vstack([block(740000+20*i+j,(.02,.02,.95)) for j in range(18)]) for i in range(16)]))
    evaluate(test,count)
