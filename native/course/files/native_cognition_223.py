"""NumPy. Requires native_cognition_221_weights.npz in working directory."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,json
A=np.load('native_cognition_221_weights.npz')
def residuals(dataset,seed):
    u,y,clean,masks=dataset
    W,V,L,B=[A[f'ols_init_{seed}_{j}'] for j in range(4)]
    r=y-(L[0]*u+L[1]);f=.4*np.tanh(u[...,None]*B[0]+B[1])
    h=np.zeros((u.shape[1],32));pred=[]
    for a,b,c in zip(u,r,f):
        pred.append(((h@V)[:,None,:]*c).sum(2)+L[0]*a+L[1])
        s=np.c_[h,(c*b[...,None]).sum(1)/3,c.sum(1)/2,np.ones(len(h))]
        z=s@W;h+=(np.tanh(z[:,:32])-h)/(1+np.exp(-z[:,32:]))
    return np.stack([u,np.ones_like(u)],-1),y-pred,clean-pred,masks
P=np.array([-2.8893416129020277,-.07625596036112414,.5201497799630628,1.2718825622333858])
def data(seed,n,shuffle):
    r=np.random.default_rng(seed)
    x=r.uniform(1,11,(96,n,4));u=(x-6)/5
    t=r.uniform(7,8.5,(1,n,1));w=r.uniform(1,2.8,(1,n,1));p=r.uniform(0,6.28,(1,n,1))
    clean=x+2+2*np.maximum(x-t,0)+1.25*np.sin(w*x+p)
    d=r.choice([-1,1],(n,4,2))*r.uniform(2,4,(n,4,2));d[:,0]=0
    bounds=np.arange(7)*16+np.pad(r.integers(-3,4,(n,5)),((0,0),(1,1)))
    orders=np.tile([0,1,2,0,3,1],(n,1))
    if shuffle:
        for row in orders:
            r.shuffle(row)
            while np.any(row[:-1]==row[1:]):r.shuffle(row)
    age=np.zeros((96,n));seen=age.copy()
    for i,row in enumerate(orders):
        for j,k in enumerate(row):
            a,b=bounds[i,j:j+2]
            clean[a:b,i]+=d[i,k,0]*u[a:b,i]+d[i,k,1]
            age[a:b,i]=np.arange(b-a);seen[a:b,i]=k in row[:j]
    return u,clean+r.normal(size=x.shape),clean,[np.ones_like(age),seen*(age<4),seen*(age==0),seen*((age>0)&(age<4)),seen*(age>=4),(1-seen)*(age<4)]
def candidates(X,Y,dynamic,swap=False):
    n=X.shape[1];idx=np.arange(n);theta=np.zeros((n,2));energy=np.zeros(n)
    bank=np.zeros((n,4,2));valid=np.zeros((n,4),bool);stamp=np.zeros((n,4))
    C=[];Z=[];M=[]
    for j,(x,y) in enumerate(zip(X,Y)):
        c=np.concatenate([theta[:,None],np.roll(bank,1,axis=0) if swap else bank],1)
        def loss(k):
            if not j:return np.zeros((n,5))
            dif=np.einsum('tnqi,nki->tnkq',X[max(0,j-k):j],c)-Y[max(0,j-k):j,:,None,:]
            return (dif**2).mean((0,3))
        Z.append(np.stack([np.log1p(loss(1)),np.log1p(loss(3)),np.c_[np.ones(n),np.zeros((n,4))],np.c_[np.zeros(n),(j-(np.roll(stamp,1,axis=0) if swap else stamp))/96]],2))
        C.append(np.einsum('nqi,nki->nkq',x,c));M.append(np.c_[np.ones(n,bool),np.roll(valid,1,axis=0) if swap else valid])
        e=y-C[-1][:,0]
        z=np.c_[np.ones(n),np.log1p((e*e).mean(1)),np.abs(e.mean(1)),energy]
        theta+=((x*e[:,:,None]).mean(1))/(1+np.exp(-z@P))[:,None]
        energy=.7*energy+.3*z[:,1]
        if (j+1)%6==0:
            dist=((bank-theta[:,None])**2).sum(2)
            dist[~valid]=np.inf
            slot=np.where(dynamic & (dist.min(1)<1),dist.argmin(1),stamp.argmin(1))
            bank[idx,slot]=theta;valid[idx,slot]=True;stamp[idx,slot]=j+1
    return np.array(C),np.array(Z),np.array(M)
def route(C,Z,M,b):
    l=np.where(M,Z@b,-1e6)
    p=np.exp(l-l.max(-1,keepdims=True));p/=p.sum(-1,keepdims=True)
    return (C*p[...,None]).sum(-2),p
def train():
    X,Y,_,_=residuals(data(22300,144,False),0)
    C,Z,M=candidates(X,Y,True)
    b=np.zeros(4);m=v=0
    for i in range(1,301):
        pred,p=route(C,Z,M,b)
        g=np.einsum('tnq,tnkq,tnk,tnkd->d',pred-Y,C-pred[:,:,None],p,Z)/Y.size
        m=.9*m+.1*g;v=.999*v+.001*g*g
        b-=.06*m/(1-.9**i)/(np.sqrt(v/(1-.999**i))+1e-8)
    return b
def test(shuffle,b):
    D=data(32300,240,shuffle);groups={}
    for seed in range(3):
        X,Y,T,masks=residuals(D,seed)
        def save(k,p):
            e=((p-T)**2).mean(-1)
            groups.setdefault(k,[]).append(np.stack([np.sqrt((e*m).sum(0)/m.sum(0)) for m in masks],1).tolist())
        for dynamic in [False,True]:
            C,Z,M=candidates(X,Y,dynamic)
            if not dynamic:
                save('overwrite',C[:,:,0])
                # FIFO latest snapshot cycles through slots
                j=np.arange(len(X))//6
                save('snapshot',C[np.arange(len(X)),:,np.where(j==0,0,(j-1)%4+1)])
                save('hard',C[np.arange(len(X))[:,None],np.arange(len(Y[0])),np.where(M,Z[:,:,:,1],np.inf).argmin(2)])
            save('adaptive' if dynamic else 'fifo',route(C,Z,M,np.array([0,-5,0,0]))[0])
            if dynamic:
                save('learned',route(C,Z,M,b)[0])
                save("swap",route(*candidates(X,Y,True,True),b)[0])
                if seed==0:
                    yy=Y.copy();yy[27:]+=11
                    assert np.allclose(route(*candidates(X,yy,True),b)[0][:28],route(C,Z,M,b)[0][:28])
    for k,a in groups.items():print(shuffle,k,np.round(np.mean(a,(0,1)),4))
    return groups
if __name__=='__main__':
    b=train();print(b)
    json.dump(dict(router=b.tolist(),columns=['all','return16','return_first4','return_next12','return_late','new16'],standard=test(False,b),shuffled=test(True,b)),open('native_cognition_223_results.json','w'))
