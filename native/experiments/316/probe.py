"""Two supplied maps, hidden target, paired intervention budgets."""
import csv
from pathlib import Path
import numpy as np

def table(mapping):
    op,a,b,c=np.indices((2,10,10,2)).reshape(4,-1)
    v=mapping[a]+np.where(op==0,1,-1)*(mapping[b]+c)
    return np.argsort(mapping)[v%10]+10*((v<0)|(v>=10))

def vote(pair,y,ids):
    scores=(pair[:,ids]==y).sum(axis=1)
    return -1 if scores[0]==scores[1] else int(scores.argmax())

def run(seed):
    rng=np.random.default_rng(316000+seed)
    a=rng.permutation(10)
    b=a.copy()
    i,j=rng.choice(10,2,replace=False)
    b[[i,j]]=a[[j,i]]
    pair=np.stack([table(a),table(b)])
    target=int(rng.integers(2))
    order=rng.permutation(400)
    hist=order[:48]
    pool=order[48:]
    diff=pool[pair[0,pool]!=pair[1,pool]]
    assert len(diff)>=9
    faulty=rng.random(9)<.2
    for channel,errors in [('independent',faulty),('shared',np.repeat(faulty[0],9))]:
        for budget in (1,3,5,9):
            for policy,ids in [('mixed',hist),('random',pool[:budget]),('disagree',diff[:budget])]:
                wrong=np.arange(48)<29 if policy=='mixed' else errors[:budget]
                y=pair[target^wrong.astype(int),ids]
                decision=vote(pair,y,ids)
                yield channel,budget,policy,decision==target,decision==1-target,decision==-1

if __name__=='__main__':
    n=2000
    data=np.array([list(run(i)) for i in range(n)],dtype=object)
    with Path(__file__).with_name('results.csv').open('w') as f:
        out=csv.writer(f,lineterminator='\n')
        out.writerow(['channel','budget','policy','correct','wrong','abstain','correct_delta_vs_random','lo95','hi95'])
        for j in range(data.shape[1]):
            rates=data[:,j,3:].astype(float).mean(0)
            assert np.isclose(rates.sum(),1)
            d=data[:,j,3].astype(float)-data[:,j//3*3+1,3].astype(float)
            h=1.96*d.std(ddof=1)/np.sqrt(n)
            out.writerow([*data[0,j,:3],*rates,d.mean(),d.mean()-h,d.mean()+h])
