"""CPU NumPy. python3 native_cognition_261_270.py. All RNG seeds fixed."""
import os,json,itertools
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
def code(x):
    return x.astype(int)@(1<<np.arange(x.shape[-1]))
def target(r,f):
    a=np.arange(8);bits=(a[:,None]>>np.arange(3))&1
    if f=='parity':return bits.sum(1)%2
    if f=='majority':return (bits.sum(1)>=2).astype(int)
    while True:
        y=r.integers(2,size=8)
        if all((y!=y[a^d]).any() for d in (1,2,4)):return y

def history(r,n,k,lut,proxy=True):
    x=r.integers(2,size=(n,k),dtype=np.int8)
    y=lut[code(x[:,:3])]
    if proxy:x[:,3:9]=y[:,None]^(r.random((n,6))<.06)
    return x,y^(r.random(n)<.08)
def features(x,y):
    z=x.astype(float)*2-1
    c=z.T@(2.*y-1)/len(y)
    return np.stack([abs(c),abs(z.mean(0)),abs(z.T@z.mean(1)/len(y)),abs(z[:len(y)//2].T@(2.*y[:len(y)//2]-1)/(len(y)//2))],1)
def fit():
    r=np.random.default_rng(261)
    rows=[]
    for j in range(400):
        f=features(*history(r,128,32,target(r,'random'),j%2))
        rows.append(f[np.r_[0:3,r.choice(np.arange(3,32),3,replace=False)]])
    x=np.vstack(rows);y=np.tile([1,1,1,0,0,0],len(rows))
    mu=x.mean(0);sd=x.std(0);x=(x-mu)/sd
    W=r.normal(0,.5,(4,16));b=np.zeros(16);v=r.normal(0,.2,16);c=0.
    for _ in range(1800):
        i=r.integers(len(y),size=128)
        h=np.tanh(x[i]@W+b)
        d=(1/(1+np.exp(-h@v-c))-y[i])/len(i)
        dh=d[:,None]*v*(1-h*h)
        W-=.1*x[i].T@dh;b-=.1*dh.sum(0);v-=.1*h.T@d;c-=.1*d.sum()
    return mu,sd,W,b,v,c

def episode(seed,k,kind,budget,P,method):
    r=np.random.default_rng(seed)
    lut=target(r,kind)
    perm=r.permutation(k);true=np.argsort(perm)[:3]
    x,y=history(r,max(128,budget),k,lut)
    x=x[:,perm]
    def neural(n):
        m,s,W,b,v,c=P
        return np.tanh((features(x[:n],y[:n])-m)/s@W+b)@v+c
    def estimate(ids,xx,yy):
        z=code(xx[:,ids]);size=1<<len(ids)
        return (2*np.bincount(z,weights=yy,minlength=size)>np.bincount(z,minlength=size)).astype(int)
    used=0;ids=[]
    if method in ('corr','neural','random_do'):
        if method=='random_do':
            x,y=history(np.random.default_rng(seed+900000),budget,k,lut,False);x=x[:,perm]
        score=neural(budget) if method=='neural' else features(x[:budget],y[:budget])[:,0]
        ids=list(score.argsort()[-3:]);model=estimate(ids,x[:budget],y[:budget]);used=budget
    else:
        rng=np.random.default_rng(seed+200000)
        def read(row,n):
            nonlocal used
            if method in ("adaptive","lean") and not fitting_table:
                v=int(lut[int(row[true]@[1,2,4])])
                s=0
                for _ in range(6):
                    used+=1
                    s+=1 if v^int(rng.random()<.08) else -1
                    if abs(s)==2:break
                return int(s>0)
            used+=n
            return int(lut[int(row[true]@[1,2,4])]^int((rng.random(n)<.08).sum()>n//2))
        if method=='hybrid':
            used=48
            order=neural(48).argsort()[::-1];rank=np.empty(k,int);rank[order]=np.arange(k)
        fitting_table=False
        misses=0
        limit=4 if method=='unknown' else 3
        while len(ids)<limit and misses<8:
            reserve=(1 if method=="lean" else 5)*(1<<(len(ids)+1))
            if method in ('adaptive','lean'):
                if used+reserve+30>budget:break
            elif used+reserve+10+3*int(np.ceil(np.log2(k)))+10>budget:break
            a=rng.integers(2,size=k,dtype=np.int8);b=rng.integers(2,size=k,dtype=np.int8)
            b[ids]=a[ids]
            l=read(a,5);h=read(b,5)
            if l==h:misses+=1;continue
            diff=np.flatnonzero(a!=b)
            if method=='hybrid':diff=diff[rank[diff].argsort()]
            while len(diff)>1:
                if method in ('adaptive','lean') and used+reserve+18>budget:
                    diff=[];break
                j=len(diff)//2
                t=a.copy();t[diff[:j]]=b[diff[:j]]
                if read(t,3)==l:a=t;diff=diff[j:]
                else:b=t;diff=diff[:j]
            if len(diff) and read(a,5)!=read(b,5):
                ids.append(int(diff[0]));misses=0
            else:misses+=1
        fitting_table=True
        m=1<<len(ids);reps=min(15,(budget-used)//m)
        if reps%2==0:reps-=1
        assert reps>=1
        row=np.zeros(k,dtype=np.int8)
        model=[]
        for j in range(m):
            row[ids]=(j>>np.arange(len(ids)))&1
            model.append(read(row,reps))
        model=np.array(model)
    assert used<=budget
    # Exhaustive equality on union of predicted and true support, including distractors.
    union=sorted(set(ids)|set(true))
    grid=(np.arange(1<<len(union))[:,None]>>np.arange(len(union)))&1
    val=lambda cols:code(grid[:,[union.index(i) for i in cols]])
    acc=(model[val(ids)]==lut[val(true)]).mean()
    return [float(set(ids)==set(true)),float(acc==1),acc,used,len(ids)],ids,model
def main():
    P=fit();weights={f'p{j}':a for j,a in enumerate(P)}
    report={'columns':['support','exact','accuracy','calls','size'],'runs':{}}
    for k in [10,100,1000]:
        for kind in ['majority','parity','random']:
            for method in ['corr','neural','random_do','active','hybrid','unknown','adaptive','lean']:
                for budget in ([128,256,384] if method in ('active','adaptive','lean') else [256]):
                    key=f'{k}_{kind}_{method}_{budget}'
                    rows=[episode(72000+i,k,kind,budget,P,method) for i in range(64)]
                    a=np.array([z[0] for z in rows])
                    report['runs'][key]=dict(mean=a.mean(0).tolist(),rows=a.tolist())
                    if method in ('active','adaptive') and budget==256:
                        weights[key]=np.array([ids+[-1]*(3-len(ids))+list(m)+[-1]*(8-len(m)) for _,ids,m in rows])
                    if k==1000:print(key,np.round(a.mean(0),3),flush=True)
    np.savez_compressed('native_cognition_261_270_weights.npz',**weights)
    with open('native_cognition_261_270_results.json','w') as f:json.dump(report,f)
    report['transfer']=transfer(weights)
    report['continuous']=continuous()
    with open('native_cognition_261_270_results.json','w') as f:json.dump(report,f,indent=2)

def transfer(weights):
    # Learn two reusable operators by majority over recovered three-input tables.
    funcs=[]
    for name in ['majority','parity']:
        a=weights['1000_'+name+'_adaptive_256'][:,3:]
        a=a[(a>=0).all(1)]
        funcs.append((a.mean(0)>.5).astype(int))
    r=np.random.default_rng(451)
    x=(np.arange(64)[:,None]>>np.arange(6))&1
    l=code(x[:,:3]);v=code(x[:,3:])
    def combine(f):
        return np.array([(np.bitwise_and,np.bitwise_or,np.bitwise_xor)[j](a[l],b[v]) for a in f for b in f for j in range(3)])
    pool=combine(funcs)
    truth=combine([target(r,'majority'),target(r,'parity')])
    results=[]
    for trial in range(240):
        y=truth[trial%12]
        i=r.choice(64,16,replace=False);obs=y[i]^(r.random(16)<.08)
        guess=pool[(pool[:,i]!=obs).sum(1).argmin()]
        results.append([np.array_equal(guess,y),(guess==y).mean()])
    return dict(operators=np.array(funcs).tolist(),exact=float(np.mean(results,0)[0]),accuracy=float(np.mean(results,0)[1]))
def continuous():
    # Hidden common cause H. Known basis, unknown coefficients. No H fed to learners.
    r=np.random.default_rng(269)
    def draw(n,randomize):
        h=r.normal(size=n)
        x=r.normal(size=n) if randomize else h+.3*r.normal(size=n)
        return np.c_[np.ones(n),x,x*x],.7*x*x-.5*x+1.5*h+.1*r.normal(size=n)
    z=np.linspace(-2,2,101);Q=np.c_[np.ones(len(z)),z,z*z]
    out={}
    for randomize in [False,True]:
        rows=[]
        for _ in range(128):
            X,y=draw(256,randomize)
            w=np.linalg.lstsq(X,y,rcond=None)[0]
            rows.append([w[1],np.sqrt(np.mean((Q@w-(.7*z*z-.5*z))**2))])
        out[str(randomize)]=np.mean(rows,0).tolist()
    return out
if __name__=='__main__':main()
