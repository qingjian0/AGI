"""Exact probability propagation over sufficient counts. Python 3, no dependencies.
H0: B=A xor E; H1: A=B xor E; H2: A=C, B=C xor E.
Root uniform, P(E=0)=q. A fresh unit per observation or intervention."""
from collections import defaultdict
from functools import lru_cache
from math import log2
import json
def entropy(p):
    return -p*log2(p)-(1-p)*log2(1-p)
def experiment(q,assume,limit=32):
    @lru_cache(None)
    def posterior(state):
        a,b,c,d=state
        v=((2*assume)**a*(2-2*assume)**b,(2*assume)**c*(2-2*assume)**d,1.)
        return tuple(x/sum(v) for x in v)
    def step(s,j):
        return tuple(x+(i==j) for i,x in enumerate(s))
    @lru_cache(None)
    def optimal(s):
        p=posterior(s)
        if sum(s)==limit:return max(p),0
        def value(i):
            m=.5+(assume-.5)*p[i]
            return m*optimal(step(s,2*i))[0]+(1-m)*optimal(step(s,2*i+1))[0]
        return max((value(i),i) for i in range(2))
    def choose(s,policy):
        p=posterior(s)
        if policy=='fixed_A':return 1.
        if policy=='random':return .5
        if policy=='alternate':return float(sum(s)%2==0)
        if policy=='optimal':return float(optimal(s)[1]==0)
        def info(t):return entropy(.5+(assume-.5)*t)-t*entropy(assume)-(1-t)
        diff=info(p[0])-info(p[1])
        return .5 if abs(diff)<1e-13 else float(diff>0)
    out={}
    for policy in ['fixed_A','random','alternate','information','optimal']:
        prob={(0,0,0,0):[1.,1.,1.]}
        report={}
        for n in range(limit+1):
            if n in [0,2,4,8,16,32]:
                acc=[0.]*3;cf=0.;mass=[0.]*3
                for s,v in prob.items():
                    p=posterior(s)
                    winners=[i for i in range(3) if max(p)-p[i]<1e-13]
                    # Flip A on same unit. B flips iff H0, under fixed XOR noise.
                    for i in range(3):
                        mass[i]+=v[i]
                        if i in winners:acc[i]+=v[i]/len(winners)
                        cf+=v[i]*((p[0]>.5)==(i==0))/3
                assert max(abs(m-1) for m in mass)<1e-10
                report[n]=dict(accuracy=sum(acc)/3,by_world=acc,flip_A_counterfactual=cf)
            if n==limit:break
            nxt=defaultdict(lambda:[0.,0.,0.])
            for s,v in prob.items():
                a=choose(s,policy)
                for action,weight in enumerate([a,1-a]):
                    if weight==0:continue
                    yes=nxt[step(s,2*action)];no=nxt[step(s,2*action+1)]
                    for i in range(3):
                        chance=q if i==action else .5
                        yes[i]+=v[i]*weight*chance;no[i]+=v[i]*weight*(1-chance)
            prob=nxt
        out[policy]=report
        if policy=='optimal' and q==assume:assert abs(report[limit]['accuracy']-optimal((0,0,0,0))[0])<1e-10
    if q==assume:assert all(out['optimal'][limit]['accuracy']>=r[limit]['accuracy']-1e-10 for r in out.values())
    optimal.cache_clear();posterior.cache_clear()
    return out
if __name__=='__main__':
    results={}
    for q,assume in [(.9,.9),(.7,.7),(.7,.9),(.9,.7)]:
        a=experiment(q,assume)
        for m,r in a.items():print(q,assume,m,[round(x['accuracy'],5) for x in r.values()],r[32])
        results[f'true_{q}_assumed_{assume}']=a
    # Two possible strengths, equal prior. Use passive observations to select
    # the strength by likelihood; these extra observations are not interventions.
    from math import comb
    def calibrated(q,n):
        a=results[f'true_{q}_assumed_0.7']['information'][32]['accuracy']
        b=results[f'true_{q}_assumed_0.9']['information'][32]['accuracy']
        prob=sum(comb(n,j)*q**j*(1-q)**(n-j) for j in range(n+1)
                 if .7**j*.3**(n-j)>.9**j*.1**(n-j))
        return prob*a+(1-prob)*b
    results['calibration']={q:{n:calibrated(q,n) for n in (8,16,32,64)} for q in (.7,.9)}
    print(results['calibration'])
    json.dump(results,open('native_cognition_228_results.json','w'),indent=2)
