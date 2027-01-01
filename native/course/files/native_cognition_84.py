"""第84课。OPENBLAS_NUM_THREADS=1 python native_cognition_84.py，仅需NumPy。"""
import numpy as np
from itertools import product
paths=np.array(list(product([-1,1],repeat=8)),dtype=float)
# 三个水箱初始各100。每步沿一条已知管道转移，方向隐藏。用独立校准实验拟合流量。
edges=np.array([[1,-1,0],[0,1,-1],[-1,0,1]])
pipes=np.array([0,1,2,0,1,2,0,1])
vol=np.array([2,3,4,5,2,3,4,5])
def fit(r):
    before=r.normal(100,2,(300,3))
    cmd=r.choice([-1,1],300)*r.integers(1,6,300)
    j=r.integers(0,3,300)
    after=before+cmd[:,None]*edges[j]+r.normal(0,.3,(300,3))
    w=np.linalg.lstsq(np.eye(3)[j]*cmd[:,None],after-before,rcond=None)[0]
    return w-w.mean(1,keepdims=True)
def sensor(path):
    return 100+np.cumsum(path[:,:,None]*vol[None,:,None]*edges[pipes],axis=1)
def distances(x,y):
    return np.maximum(0,(x*x).sum(1)[:,None]+(y*y).sum(1)-2*x@y.T)
def infer(reports,levels,w,r,sigma):
    # 无隐藏真值输入。独立通道假设下按方向提示的对数似然加权。
    cost=-.5*np.log(.88/.12)*reports.sum(1)@paths.T
    incr=paths[:,:,None]*vol[None,:,None]*w[pipes]
    sim=100+incr.cumsum(1)
    # 已知体积守恒，去掉总量方向的测量偏差。
    levels=levels-levels.mean(2,keepdims=True)+100
    # 从末态反推到初始位置，与正向模拟末态残差代数等价，避免重复计分。
    back=levels[:,-1,None,:]-incr.sum(1)[None,:,:]
    reverse=((back-100)**2).sum(2)/2
    assert np.allclose(reverse,distances(levels[:,-1],sim[:,-1])/2,atol=1e-7)
    all_obs=distances(levels.reshape(len(levels),-1),sim[:,[1,3,5,7]].reshape(256,-1))/2
    tie=r.random(cost.shape)*1e-8
    def pick(z):return paths[(z+tie).argmin(1)]
    vote=np.sign(reports.sum(1))
    return [reports[:,0],vote,pick(cost+reverse/sigma**2),pick(all_obs),pick(cost+all_obs/sigma**2)], (reports==reports[:,:1]).all((1,2))
def trial(seed,sigma):
    r=np.random.default_rng(seed)
    w=fit(r)
    n=1000
    y=r.choice([-1.,1.],(n,8))
    flips=r.random((n,3,8))<.12
    fake=y.copy()
    fake[np.arange(n),r.integers(8,size=n)]*=-1
    noise=r.normal(size=(n,4,3))
    out=[]
    for i in range(4):
        reports=y[:,None,:]*np.where(flips,-1,1) if i==0 else np.repeat((y if i==1 else fake)[:,None,:],3,1)
        levels=sensor(fake if i==3 else y)[:,[1,3,5,7]]+sigma*noise
        answers,same=infer(reports,levels,w,r,sigma)
        # 以下才调用隐藏方向评分
        good=[(a==y).all(1) for a in answers]
        out.append([*[g.mean() for g in good],same.mean(),(~good[0]&good[-1]).mean(),(good[0]&~good[-1]).mean()])
    return out
if __name__=='__main__':
    for sigma in [1,3]:
        print("sensor sigma",sigma)
        z=100*np.array([trial(8400+s,sigma) for s in range(5)])
        print('5 seeds x 1000 paired worlds. Exact 8-step path %. Columns single, vote, vote+reverse, four sensors only, fused, unanimous, rescued fraction, spoiled fraction')
        for label,d in zip(['independent','clean','shared wrong move','shared wrong move + biased sensors'],z.transpose(1,0,2)):
            print(label,d.mean(0).round(3),'fused seeds',d[:,4].round(2))
