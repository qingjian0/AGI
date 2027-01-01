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

def play(y,method):
    n,t,k=y.shape
    rng=np.random.default_rng(780)
    i=np.arange(n)
    w=np.zeros((n,k));l=w.copy()
    up=w.copy();down=w.copy()
    left=np.zeros(n,int);target=left.copy()
    ref=np.zeros(n);total=ref.copy();direction=ref.copy()
    hist=[]
    for j in range(t):
        a=(rng.beta(1+w,1+l)-cost[:k]).argmax(1)
        testing=left>0
        a[testing]=target[testing]
        r=y[i,j,a]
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
        if method=='verify':
            total[testing]+=r[testing]
            left[testing]-=1
            reset=testing&(left==0)&((total/6-ref)*direction>.12)
            target[alarm]=a[alarm]
            left[alarm]=6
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
    return np.stack(hist,1)

def run(dataset):
    clean=dataset['clean'][:,:,:5]
    bad=clean.copy()
    fault=np.full(clean.shape[:2],-1)
    for i in range(len(clean)):
        for b in [1,3,5]:
            col=(3*i+b//2)%5
            sl=slice(192*b,192*(b+1))
            bad[i,sl,col]=0
            fault[i,sl]=col
    assert np.all((bad==clean)|(np.arange(5)==fault[:,:,None]))
    result={}
    for label,y in [('ordered',dataset['ordered'][:,:,:5]),('clean',clean),('fault',bad)]:
        table=result[label]={}
        for method in ['global','local','evidence','verify']:
            h=play(y,method)
            r,u,alarm,reset,testing,a=h.transpose(2,0,1)
            v=u.mean(1)
            if method=='global':base=v
            d=v-base
            row=table[method]=dict(success=r.mean(),utility=v.mean(),alarms=alarm.sum(1).mean(),resets=reset.sum(1).mean(),verification_steps=testing.sum(1).mean(),delta=d.mean(),se=d.std(ddof=1)/np.sqrt(len(d)),per_stream=v.tolist())
            if label=='ordered':
                row['first32']=u.reshape(16,6,192)[:,1:,:32].mean()
                if method=='global':assert abs(v.mean()-.27457763671875)<1e-9
            if label=='fault':
                active=(fault>=0)&(reset>0)
                correct=active&(fault==a)
                row.update(trigger_matches=int(correct.sum()),triggers_during_fault=int(active.sum()),episodes_hit=int(correct.reshape(16,6,192).any(2).sum()),affected_slots=int(active.sum())*(5 if method=='global' else 1))
            print(label,method,{k:round(x,4) for k,x in row.items() if k!='per_stream'})
    with open('native_cognition_240_results.json','w') as f:json.dump(result,f,indent=2)
if __name__=='__main__':run(data())
