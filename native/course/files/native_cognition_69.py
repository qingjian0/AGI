"""第69课。NumPy。三对独立的二元变量，方向和共同原因在观测上不可区分。"""
import numpy as np
from itertools import permutations,combinations,product
def source(r):
    # 已知方向的源域。分别估计观测相关与干预效应的比例。
    rho=np.linspace(.45,.85,40)[:,None]
    def samples():
        return np.where(r.random((40,512))<(1+rho)/2,1.,-1.).mean(1)
    obs,effect=samples(),samples()
    return obs@effect/(obs@obs)

def entropy(p):
    p=np.clip(p,1e-10,1-1e-10)
    return -p*np.log2(p)-(1-p)*np.log2(1-p)

def evaluate(seed):
    r=np.random.default_rng(seed)
    scale=source(r)
    n=1200
    rows=np.arange(n)
    # 0=共同原因，1=左到右，2=右到左。每一对均有相同的观测分布。
    kind=r.integers(3,size=(n,3))
    signs=r.choice([-1,1],(n,6))
    perm=r.random((n,6)).argsort(1)
    mapping=np.take_along_axis(np.arange(6)[perm.argsort(1)],perm,1)
    assert (mapping==np.arange(6)).all()
    x=r.choice([-1,1],(n,128,3))
    y=x*np.where(r.random(x.shape)<.82,1,-1)
    obs=np.stack([x,y],3).reshape(n,128,6)*signs[:,None,:]
    obs=np.take_along_axis(obs,perm[:,None,:],2)
    cov=obs.transpose(0,2,1)@obs/128
    cov[:,np.arange(6),np.arange(6)]=0
    partner=abs(cov).argmax(2)
    assert (np.take_along_axis(partner,partner,1)==np.arange(6)).all()
    # 用可见列号确定组内顺序；不使用真实编码或隐藏方向。
    left=np.where(partner>np.arange(6))[1].reshape(n,3)
    right=np.take_along_axis(partner,left,1)
    pairs=np.stack([left,right],2).reshape(n,6)
    ids=np.take_along_axis(perm,pairs,1)
    assert (ids[:,::2]^1==ids[:,1::2]).all()
    rho=cov[rows[:,None],left,right]
    est=np.clip(rho*scale,-.98,.98)
    # 模拟器：强制某列取+1时，另一列的条件均值；-1时符号相反。
    effect=.64*signs[:,::2]*signs[:,1::2]
    true=np.take_along_axis(effect,ids//2,1)*(np.take_along_axis(kind,ids//2,1)==1+ids%2)
    actual=np.where(true[:,::2]!=0,1,np.where(true[:,1::2]!=0,2,0))
    uniforms=r.random((96,n,6))
    random_actions=r.integers(6,size=(96,n))
    # 新任务：两组同时各固定一列，预测两个自由端是否相同。
    combos=np.array([(2*i+a,2*j+b) for i,j in combinations(range(3),2) for a,b in product(range(2),repeat=2)])
    def joint(e):
        return (1+e[:,combos[:,0]]*e[:,combos[:,1]])/2
    target=joint(true)
    scores=[]
    for method in ['random','round','active','empirical','unit']:
        logp=np.zeros((n,3,3))
        count=np.zeros((n,6))
        total=count.copy()
        result=[]
        for t in range(97):
            p=np.exp(logp-logp.max(2,keepdims=True))
            p/=p.sum(2,keepdims=True)
            prob=p[:,:,1:].reshape(n,6)
            e=np.repeat(np.clip(rho,-.98,.98) if method=='unit' else est,2,1)
            if t in [0,12,24,48,96]:
                pred=prob*e
                if method=='empirical': pred=total/np.maximum(count,1)
                acc=(p.argmax(2)==actual)
                result.append([acc.mean(),acc.all(1).mean(),abs(pred-true).mean()/2,
                               abs(joint(pred)-target).mean()])
            if t==96: break
            if method=='random': action=random_actions[t]
            elif method=='round': action=np.full(n,t%6)
            else:
                info=entropy((1+prob*e)/2)-(1-prob)-prob*entropy((1+e)/2)
                action=info.argmax(1)
            z=np.where(uniforms[t,rows,action]<(1+true[rows,action])/2,1,-1)
            logp[rows,action//2,1+action%2]+=np.log1p(z*e[rows,action])
            count[rows,action]+=1
            total[rows,action]+=z
        scores.append(result)
    return scale,scores
if __name__=='__main__':
    runs=[evaluate(s) for s in range(6900,6905)]
    print('5 seeds x 1200 systems. All recovered pairings verified. Source slopes:',[round(float(a),4) for a,b in runs])
    print('budgets 0 12 24 48 96. Columns: pair accuracy %, all3 %, single probability MAE pp, double probability MAE pp')
    d=np.array([b for a,b in runs])*100
    for m,name in enumerate(['random','round robin','active','same active actions, raw averages (first two columns N/A)','active with fixed slope 1']):
        if m==3: d[:,m,:,:2]=np.nan
        print(name,d[:,m].mean(0).round(3))
        print('48 double MAE by seed',d[:,m,3,3].round(3))
