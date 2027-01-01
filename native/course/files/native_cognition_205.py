"""CPU, Python 3 + numpy. python3 native_cognition_205.py"""
from functools import lru_cache
import json
import numpy as np
B=24
fee=.005
# X->Y, Y->X, latent U->X,Y. Rows are P(other equals forced bit).
def table(p):
    return np.array([[p,.5,.5],[.5,p,.5]])
def policy(p,cost):
    P=table(p)
    @lru_cache(None)
    def solve(n,k,m,l):
        b=B-n*cost[0]-m*cost[1]
        w=P[0]**k*(1-P[0])**(n-k)*P[1]**l*(1-P[1])**(m-l)
        w/=w.sum()
        vals=[1-w.max(),np.inf,np.inf]
        for a,c in enumerate(cost):
            if b<c:continue
            j=2*a
            s=[n,k,m,l];s[j]+=1
            loss0=solve(*s)[0]
            s[j+1]+=1
            loss1=solve(*s)[0]
            u=w@P[a]
            vals[1+a]=fee*c+(1-u)*loss0+u*loss1
        act=int(np.argmin(vals))
        return vals[act],act-1,w
    solve(0,0,0,0)
    return solve
def trial(seed,p,cost):
    r=np.random.default_rng(seed+205)
    h=np.repeat(np.arange(3),1000);N=len(h)
    # Coupled observational samples have identical distribution under every world.
    x=r.integers(2,size=(1000,100));y=x^(r.random(x.shape)>p)
    assert np.mean(np.tile((x==y).mean(1)>.5,3)==h)==1/3
    # Same independent outcome streams per action for all policies.
    # Symmetry makes do(0) and do(1) equally informative.
    outcomes=r.random((N,2,B))<table(p).T[h,:,None]
    sols={v:policy(v,cost) for v in set([p,.9,.7])}
    result={}
    for mode in ['passive','cheap','random','balanced','dp','frozen','estimated']:
        assumed=.9 if mode=='frozen' else p
        solve=sols[assumed]
        vals=[]
        for i in range(N):
            if mode=='estimated':
                assumed=.9 if (x[i%1000]==y[i%1000]).mean()>=.8 else .7
                solve=sols[assumed]
            state=[0]*4;spent=0
            while True:
                _,action,w=solve(*state)
                if mode=='passive':break
                if mode=='cheap':action=cost.index(1)
                if mode=='random':action=int(r.integers(2)) if B-spent>=2 else cost.index(1)
                if mode=='balanced':action=int(state[0]>state[2])
                if action<0 or spent+cost[action]>B:break
                j=2*action
                state[j+1]+=int(outcomes[i,action,state[j]])
                state[j]+=1;spent+=cost[action]
            correct=int(w.argmax()==h[i])
            err=np.mean((table(assumed)@w-table(p)[:,h[i]])**2)
            vals.append([correct,spent,1-correct+fee*spent,err,state[0],state[2]])
        result[mode]=np.mean(vals,axis=0).tolist()
        if mode=='dp':
            result['expected_loss']=float(solve(0,0,0,0)[0])
            result['first_action']=int(solve(0,0,0,0)[1])
    return result
if __name__=='__main__':
    report={'columns':['accuracy','cost','loss','effect_probability_mse','do_X','do_Y'],'budget':B,'fee':fee}
    for name,p,cost in [('base',.9,(1,2)),('reversed',.9,(2,1)),('weak',.7,(2,1))]:
        raw=[trial(i,p,cost) for i in range(5)]
        mean={k:np.mean([d[k] for d in raw],0).tolist() for k in raw[0]}
        report[name]=dict(p=p,cost=cost,raw=raw,mean=mean)
        print(name,{k:np.round(v,5) for k,v in mean.items()})
    with open('native_cognition_205_results.json','w') as f:json.dump(report,f,indent=2)
