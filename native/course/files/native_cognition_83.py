"""第83课。Python 3 标准库。模拟二叉决策树，按需访问带噪声的路径核验器。"""
import random,statistics
from functools import lru_cache
N=8
B=32
methods=['once','repeat','backtrack','beam','local','bisect','guarded']
def trial(seed,faults,noise,method):
    r=random.Random(seed)
    truth=tuple(r.randrange(2) for _ in range(N))
    bad=set(r.sample(range(N),faults))
    # 边提示固定；置信度只在部分错误上降低。错误路径后续提示随机。
    conf=[r.random()*.8+(.2 if j not in bad else 0) for j in range(N)]
    rng=random.Random(seed+123456789)
    cost=[0,0]
    @lru_cache(None)
    def hint(path):
        j=len(path)
        if path==truth[:j]:return truth[j]^int(j in bad),conf[j]
        q=random.Random(str((seed,path)))
        return q.randrange(2),q.random()
    def read(p):
        cost[0]+=1
        return hint(p)
    def check(p,n=1):
        cost[1]+=n
        return sum((p==truth[:len(p)])^(rng.random()<noise) for _ in range(n))>n//2
    def finish(p):
        while len(p)<N:p+=read(p)[:1]
        return p
    loc=None
    if method=='beam':
        beam=[((),0)]
        for j in range(N):
            cand=[]
            for p,s in beam:
                bit,c=read(p)
                for z in (bit,1-bit):
                    q=p+(z,)
                    score=s+(c if z==bit else 0)
                    if j%2:score+=3*check(q)
                    cand.append((q,score))
            beam=sorted(cand,key=lambda e:-e[1])[:2]
        ans=beam[0][0]
    elif method=='guarded':
        # 完整路径先验收。缓存原路径读数，分叉后的节点需再次付费。
        p=finish(())
        ans=p
        if not check(p,3):
            ans=()
            for j in range(N):
                bit=p[j] if ans==p[:j] else read(ans)[0]
                q=ans+(bit,)
                # 预留后续每步一次读取和一次核验。
                spare=B-sum(cost)-2*(N-j-1)
                ok=check(q)
                if spare>=3 and check(q)!=ok:ok=check(q)
                if not ok:
                    if loc is None:loc=j
                    bit=1-bit
                ans+=(bit,)
    elif method=='local':
        ans=()
        while len(ans)<N:
            bit=read(ans)[0]
            if not check(ans+(bit,),3):
                if loc is None:loc=len(ans)
                bit=1-bit
            ans+=(bit,)
    else:
        p=finish(())
        ans=p
        if method=='repeat':
            for _ in range(3):ans=finish(())
        if method=='backtrack':
            # 低置信度优先尝试两处，完整路径验收
            order=sorted(range(N),key=lambda j:hint(p[:j])[1])
            if not check(p,3):
                for j in order[:2]:
                    q=finish(p[:j]+(1-p[j],))
                    if check(q,3):ans=q;break
        if method=='bisect' and not check(p,3):
            lo,hi=0,N
            while hi-lo>1:
                mid=(hi+lo)//2
                if check(p[:mid],3):lo=mid
                else:hi=mid
            loc=lo
            q=finish(p[:lo]+(1-p[lo],))
            if check(q,5):ans=q
    # 首个实际改写的位置和内部诊断分开计分。未改写也计入分母。
    init=()
    for j in range(N):init+=hint(init)[:1]
    edit=next((i for i in range(N) if ans[i]!=init[i]),None)
    first=min(bad) if bad else None
    assert sum(cost)<=B
    return (ans==truth,edit==first,loc==first,*cost,sum(cost))

if __name__=='__main__':
    print('N=8, budget 32, 3000 paired trees per setting. Accuracy %, first edit correct % (no fault: unchanged %), diagnosis % where available, mean reads/checks/total')
    for faults,noise in [(0,.1),(1,0),(1,.1),(2,.1),(1,.25)]:
        print('faults',faults,'verification noise',noise)
        for method in methods:
            data=[trial(83000+i,faults,noise,method) for i in range(3000)]
            z=[statistics.mean(c) for c in zip(*data)]
            print(method,*(round(t*100,2) for t in z[:2]),round(z[2]*100,2) if method in ['local','bisect','guarded'] else '-',*(round(t,2) for t in z[3:]))
