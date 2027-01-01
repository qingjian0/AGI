"""第86课。OPENBLAS_NUM_THREADS=1 python native_cognition_86.py。只需NumPy。"""
import numpy as np
from itertools import product
def data(r,kind,lo,hi,n,steps):
    radius=r.uniform(lo,hi,(n,1))
    phase=r.uniform(0,2*np.pi,(n,1))+np.arange(steps)*r.uniform(.24,.49,(n,1))
    x=radius*np.cos(phase)
    v=radius*np.sin(phase)
    y=[v,v+x,v+x*x][kind]
    return np.stack([x,y],2)+r.normal(0,.005,(n,steps,2)),radius[:,0]**2

def features(X):
    x,y=X.transpose(2,0,1)
    return np.stack([x,y,x*x,x*y,y*y,x**3,x*x*y,x*y*y,y**3,x**4,x**3*y,x*x*y*y,x*y**3,y**4],2)

def matrices(F):
    # 用跨轨迹方差排除常数；最小化同一轨迹内的方差。
    d=(F-F.mean(1,keepdims=True)).reshape(-1,F.shape[-1])
    z=F.reshape(d.shape)
    return d.T@d/len(d),np.cov(z.T,bias=True)
def numeric(F):
    A,B=matrices(F)
    e,U=np.linalg.eigh(B)
    R=U[:,e>1e-10]/np.sqrt(e[e>1e-10])
    return R@np.linalg.eigh(R.T@A@R)[1][:,0]
# 穷举最多四项，系数在 -2 至 2 之间
from itertools import combinations
def dictionary():
    rows=[]
    for k in (1,2,3,4):
        for idx in combinations(range(14),k):
            for val in product([-2,-1,1,2],repeat=k):
                if val[0]<0 or all(abs(v)==2 for v in val):continue
                u=np.zeros(14)
                u[list(idx)]=val
                rows.append(u)
    return np.array(rows)
C=dictionary()
C3=C[(C!=0).sum(1)<=3]
def symbolic(F,C=C):
    A,B=matrices(F)
    return C[np.argmin(((C@A)*C).sum(1)/((C@B)*C).sum(1))]
def neural(r,X):
    # 2-24-1 tanh网络，输入仅含原始坐标。无能量标签。
    x=X.reshape(-1,2)
    w=[r.normal(0,.8,(2,24)),r.normal(0,.6,24),r.normal(0,.2,24)]
    m=[0]*3
    v=[0]*3
    for t in range(1,1001):
        h=np.tanh(x@w[0]+w[1])
        p=(h@w[2]).reshape(X.shape[:2])
        a=p-p.mean(1,keepdims=True)
        b=p-p.mean()
        var=np.mean(b*b)
        assert var>1e-12
        d=2*(a-b*np.mean(a*a)/var).ravel()/(var*p.size)
        dh=d[:,None]*w[2]*(1-h*h)
        for j,g in enumerate([x.T@dh,dh.sum(0),h.T@d]):
            m[j]=.9*m[j]+.1*g
            v[j]=.999*v[j]+.001*g*g
            w[j]-=.008*m[j]/(1-.9**t)/(np.sqrt(v[j]/(1-.999**t))+1e-8)
    return lambda z:np.tanh(z@w[0]+w[1])@w[2]

def test(seed,kind):
    r=np.random.default_rng(8600+seed)
    X,_=data(r,kind,.3,1.3,40,24)
    F=features(X)
    lin=numeric(X)
    sym=symbolic(F)
    three=symbolic(F,C3)
    num=numeric(F)
    net=neural(r,X)
    models=[lambda z:z@lin,lambda z:features(z)@three,lambda z:features(z)@sym,lambda z:features(z)@num,net]
    scores=[]
    for lo,hi in [(.3,1.3),(1.4,2.)]:
        z,y=data(r,kind,lo,hi,100,48)
        row=[]
        for model in models:
            p=model(z)
            assert p.std()>1e-9 and model(X).std()>1e-9
            row.append([100*p.var(1).mean()/p.var(),abs(np.corrcoef(y,p.mean(1))[0,1]),p.std()/model(X).std()])
        scores.append(row)
    return scores,sym
if __name__=='__main__':
    print('dictionary',len(C),'rows linear, sparse3, sparse4, polynomial, MLP. Columns within/total variance %, abs Pearson r vs radius squared, test/train std')
    for kind in range(3):
        runs=[test(s,kind) for s in range(5)]
        d=np.array([a for a,b in runs])
        print('kind',kind,'discovered coefficients and counts',np.unique([b for a,b in runs],axis=0,return_counts=True))
        print('in range, extrapolation',d.mean(0).round(5))
        print('MLP extrapolation per seed',d[:,1,-1].round(4))
