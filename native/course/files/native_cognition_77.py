"""第77课。OPENBLAS_NUM_THREADS=1 python native_cognition_77.py。仅依赖NumPy。"""
import numpy as np
from itertools import product
from math import comb
grid=np.array(list(product([0,1],repeat=5)),dtype=np.int16)
t,c,h,x,y=grid.T
base=np.stack([1+0*t,t,0*t,c,h,x^y])
# 只给搜索器变量、常量和运算符，按32点上的逻辑等价性去重，无需测试标签。
def generate():
    seen=set()
    layers=[[],[],[]]
    def add(k,v,name):
        key=v.tobytes()
        if key not in seen:
            seen.add(key)
            layers[k].append((v,name))
    for v,name in zip([t,c,h,x,y,0*t,1+0*t],'tchxy01'):add(0,v,name)
    for k in (1,2):
        for j in range(k):
            for v,s in layers[j]:
                for u,b in layers[k-1-j]:
                    for op,z in [('&',v&u),('|',v|u),('^',v^u)]:
                        add(k,z,'('+s+op+b+')')
    return [(v,n,k) for k,L in enumerate(layers) for v,n in L if not (base==v).all(1).any()]
library=generate()
H=np.stack([r[0] for r in library])
size=np.array([r[2] for r in library])
# 模拟器真值只用于提供查询结果和最终评测
new=np.stack([t^c,h&x,c|y,(x^y)&h,(t&c)^x,(c|h)^t])
outside=np.stack([t^c^h^x^y,(t&c)^(x&y),((t&x)|(c&y))^h])
for v in new:assert (H==v).all(1).any()
for v in outside:assert not (H==v).all(1).any()
def cutoff(p):
    return next(i for i in range(37) if sum(comb(36,j)*p**j*(1-p)**(36-j) for j in range(i+1,37))<=.05)

def trial(seed,truth,p):
    r=np.random.default_rng(seed)
    n=100*len(truth)
    actual=np.repeat(truth,100,axis=0)
    order=r.random((n,32)).argsort(1)
    rows=np.arange(n)[:,None]
    fit,verify,test=np.split(order,[12,20],axis=1)
    def observe(idx):
        return (actual[rows,idx][:,:,None]^(r.random((*idx.shape,3))<p)).sum(2)
    votes=observe(fit)
    def errors(A):
        return (votes[:,None,:]+A[:,fit].transpose(1,0,2)*(3-2*votes[:,None,:])).sum(2)
    loss=errors(base)
    old=base[loss.argmin(1)]
    alarm=loss.min(1)>cutoff(p)
    choice=(errors(H)+.25*size).argmin(1)
    proposal=H[choice]
    v=observe(verify)
    scores=[]
    # 4次核验点、每点3次测量。主动优先选择新旧公式预测不同的点。
    disagree=proposal[rows,verify]!=old[rows,verify]
    chosen=np.argsort(~disagree,axis=1,kind='stable')[:,:4]
    clean=actual[rows,test]
    def report(model,take):
        err=(model[rows,test]!=clean).mean(1)
        return [take.mean(),err.mean(),(err==0).mean(),(model==actual).all(1).mean()]
    scores.append(report(old,np.zeros(n,bool)))
    scores.append(report(np.where(alarm[:,None],proposal,old),alarm))
    for idx in [np.tile(np.arange(4),(n,1)),chosen]:
        delta=(old[rows,verify]-proposal[rows,verify])*(3-2*v)
        take=alarm & (delta[rows,idx].sum(1)>=2)
        scores.append(report(np.where(take[:,None],proposal,old),take))
    # 额外检查：核验点上新公式自身的绝对失配。未过关时保留旧版并标为待查。
    residual=(v+proposal[rows,verify]*(3-2*v))[rows,chosen].sum(1)
    limit=next(i for i in range(13) if sum(comb(12,j)*p**j*(1-p)**(12-j) for j in range(i+1,13))<=.05)
    take=take & (residual<=limit)
    scores.append(report(np.where(take[:,None],proposal,old),take))
    return scores
if __name__=='__main__':
    print('new candidate count',len(H),'5 seeds x 100 trials per rule; 12 discovery, 8 verification pool (use 4), 12 test')
    print('rows old, alarm+replace, random verify, disagreement verify, disagreement + absolute check')
    print('percent: replacement, held-out error, perfect held-out, exact all 32')
    for p in (.05,.2):
        print('flip',p,'alarm when mismatches >',cutoff(p))
        for name,truth in [('known',base),('new',new),('outside',outside)]:
            d=100*np.array([trial(7700+i,truth,p) for i in range(5)])
            print(name,d.mean(0).round(3),'checked test error by seed',d[:,4,1].round(2))
