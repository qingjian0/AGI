"""第85课。NumPy。每个世界中四个传感器的单位未知。"""
import numpy as np

def discover(X):
    # 仅观察变化量。寻找低波动线性组合，要求最小与次小奇异值明显分离。
    _,s,V=np.linalg.svd(X,full_matrices=False)
    return V[-1] if s[-1]<.25*s[-2] else None

def rms(x):return np.sqrt(np.mean(x*x))
def correct(x,w):
    return x if w is None else x-np.outer(x@w,w)

def run(seed):
    r=np.random.default_rng(seed)
    scale=r.uniform(.6,1.8,4)
    changed=scale.copy()
    changed[0]*=2.5
    def sample(n,g,kind):
        pairs=np.array([(0,1),(1,2),(2,3)] if kind=='train' else [(0,2),(0,3),(1,3)])
        i,j=pairs[r.integers(len(pairs),size=n)].T
        d=(np.eye(4)[i]-np.eye(4)[j])*r.normal(0,5,(n,1))
        if kind in ('open','small'):d[:,0]+=r.normal(0,3 if kind=='open' else .4,n)
        truth=d*g
        return truth,truth+r.normal(0,.25,truth.shape)
    w=discover(sample(256,scale,'train')[1])
    assert w is not None
    ref=1/scale
    angle=np.degrees(np.arccos(np.clip(abs(w@ref)/np.linalg.norm(ref),0,1)))
    cutoff=1.5*rms(sample(128,scale,'train')[1]@w)
    results=[]
    for g,kind in [(scale,'transfer'),(changed,'recalibrated'),(scale,'open'),(scale,'small')]:
        probe=sample(128,g,kind)[1]
        alarm=rms(probe@w)>cutoff
        new=discover(probe) if alarm else w
        truth,x=sample(512,g,kind)
        vals=[rms(correct(x,v)-truth) for v in (None,np.ones(4)/2,w,new)]
        results.append([alarm,new is not None,*vals])
    return angle,results

if __name__=='__main__':
    runs=[run(85000+s) for s in range(500)]
    print('500 seeds; median and 95th percentile angular error in degrees',np.percentile([a for a,b in runs],[50,95]))
    print('alarm %, accepted linear constraint %, mean test RMSE: raw, unweighted sum, frozen learned, adaptive')
    for name,data in zip(['new pipes','new sensor scale','external flow','weak external flow'],np.array([b for a,b in runs]).transpose(1,0,2)):
        print(name,(data.mean(0)*[100,100,1,1,1,1]).round(5),'adaptive beats raw %',100*np.mean(data[:,-1]<data[:,2]))
