"""第68课。Python 3 + NumPy。发现共享二元信号，验证分组、遮挡预测和因果歧义。"""
import numpy as np
D=12
def discover(x):
    n=len(x)
    c=x.T@x/n
    # 独立均匀符号零假设下，Hoeffding 界 + 全部变量对联合界
    cutoff=np.sqrt(2*np.log(D*(D-1)/.05)/n)
    link=abs(c)>cutoff
    for j in range(D):
        link |= link[:,j,None]&link[None,j,:]
    groups=[np.flatnonzero(row) for j,row in enumerate(link)
            if row.sum()>1 and j==np.flatnonzero(row)[0]]
    return groups,c,link

def select(x):
    # 完全链接聚类，每一对跨组变量都需满足相关阈值。前384行建组，后128行选阈值。
    train,valid=x[:384],x[384:]
    c=train.T@train/len(train)
    parts=[[i] for i in range(D)]
    best=-1.
    while True:
        w=np.zeros_like(c)
        for g in parts:
            v=np.sign(c[g[0],g])
            w[np.ix_(g,g)]=np.outer(v,v)
        np.fill_diagonal(w,0)
        score=np.mean(valid*np.sign(valid@w))
        if score>best:
            best=score
            chosen=w
            count=sum(len(g)>1 for g in parts)
        if len(parts)==1: break
        value,i,j=max((min(abs(c[a,b]) for a in g for b in parts[j]),i,j)
                      for i,g in enumerate(parts) for j in range(i))
        if value<np.sqrt(2*np.log(D*(D-1)/.05)/len(train)): break
        parts[j]+=parts.pop(i)
    return chosen,count

def trial(k,seed,rho=0):
    r=np.random.default_rng(seed)
    signs=r.choice([-1.,1.],D)
    ids=r.permutation(np.arange(D)%k) if k else np.arange(D)
    def sample(n,noise,corr):
        z=r.choice([-1.,1.],(n,k or D))
        if corr:
            shared=r.choice([-1.,1.],(n,1))
            z=np.where(r.random(z.shape)<corr,shared,z)
        return z[:,ids]*signs*np.where(r.random((n,D))<noise,-1,1)
    x=sample(512,.12,rho)
    groups,c,link=discover(x)
    correct=np.array_equal(link,ids[:,None]==ids)
    # 每次遮住一列。三种方法均不得读取目标列测试值。
    W=np.zeros_like(c)
    one=np.zeros_like(c)
    pool=np.zeros_like(c)
    for j in range(D):
        ix=np.arange(D)!=j
        W[ix,j]=np.linalg.solve(c[ix][:,ix]+.05*np.eye(D-1),c[ix,j])
        p=np.argmax(np.where(ix,abs(c[:,j]),-1))
        one[p,j]=np.sign(c[p,j])
    for g in groups:
        orientation=np.sign(c[g[0],g])
        pool[np.ix_(g,g)]=np.outer(orientation,orientation)
    np.fill_diagonal(pool,0)
    def accuracy(y,w):
        return (1+np.mean(y*np.sign(y@w)))/2
    y=sample(512,.20,0)
    same=sample(512,.12,rho)
    chosen,count=select(x)
    exact=np.array_equal((chosen!=0)|np.eye(D,dtype=bool),ids[:,None]==ids)
    return [len(groups),correct,accuracy(same,pool),accuracy(y,one),accuracy(y,W),accuracy(y,pool),count,exact,accuracy(y,chosen)]

if __name__=='__main__':
    print('fresh seeds 78000-78099, train 512, iid test 512, shifted test 512. 12 leave-one-column-out predictions/row. Tie=0.5.')
    print('k, shared-copy probability, mean inferred k, exact partition, IID pool, shifted best single, shifted ridge, shifted pool, complete mean k, complete exact, complete shifted, original any groups rate')
    for k,rho in [(0,0),(2,0),(3,0),(4,0),(3,.6),(3,.9)]:
        a=np.array([trial(k,78000+i,rho) for i in range(100)])
        print(k,rho,np.round(a.mean(0),6),np.mean(a[:,0]>0))
    # 同一观测分布，两种生成机制。精确枚举二元变量。
    fork=np.zeros((2,2))
    direct=np.zeros_like(fork)
    for h in range(2):
        for x in range(2):
            for y in range(2):
                fork[x,y]+=.5*(.9 if h==x else .1)*(.9 if h==y else .1)
                direct[x,y]=.5*(.82 if x==y else .18)
    assert np.allclose(fork,direct)
    print('common cause',fork,'direct',direct)
    print('P(Y=1 | do(X=1)): common cause',fork[:,1].sum(),'direct',direct[1,1]/direct[1].sum())
