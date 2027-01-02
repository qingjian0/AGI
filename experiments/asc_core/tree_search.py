"""Run beside core.py with OPENBLAS_NUM_THREADS=1 python tree_search.py."""
import itertools, operator, json
from core import train, features, HARD, np, Path, ProcessPoolExecutor
from collections import Counter

def trees(lo,hi):
    if hi-lo==1:
        yield lo
    for m in range(lo+1,hi):
        for a in trees(lo,m):
            for b in trees(m,hi):
                yield (m-1,a,b)

def expr(t,ops):
    if isinstance(t,int): return 'x'+str(t)
    i,l,r=t
    a,b=expr(l,ops),expr(r,ops)
    k=ops[i]
    if k<3:return '('+a+'+-*'[k]+b+')'
    return ('max' if k==3 else 'min')+'('+a+','+b+')'

def ref(t,ops,x):
    if isinstance(t,int):return x[t]
    i,l,r=t
    return (operator.add,operator.sub,operator.mul,max,min)[ops[i]](ref(l,ops,x),ref(r,ops,x))

def worker(seed):
    w,v=train(seed)
    logits=np.array([(np.tanh(features(word,1)@w)@v)[3:8] for word in HARD])
    rng=np.random.default_rng(801+seed)
    shapes=list(trees(0,4))
    assert len(shapes)==5
    programs=list(itertools.product(itertools.product(range(5),repeat=3),shapes))
    ops=np.array([o for o,t in programs])
    # Only expressions from the closed grammar above are executed.
    xs=list(itertools.product(range(-2,3),repeat=4))
    table=np.array([[f(*x) for x in xs] for f in
        (eval('lambda x0,x1,x2,x3:'+expr(t,o)) for o,t in programs)])
    cases=[]
    mapping=np.roll(np.arange(5),-1) if seed<5 else rng.permutation(5)
    for n in range(600):
        words=rng.integers(5,size=3)
        target=words if n<300 else mapping[words]
        shape=shapes[rng.integers(5)]
        idx=rng.choice(len(xs),size=8,replace=False)
        y=np.array([ref(shape,target,x) for x in xs])
        cases.append((words,idx,y))
    results={}
    for mode in ('left','tree','sticky','adaptive','explore'):
        memory=np.zeros((5,5))
        records=[]
        misses=0
        for n,(words,idx,y) in enumerate(cases):
            if mode in ('adaptive','explore'): memory*=.92
            scores=(logits+memory)[words[:,None],ops.T].sum(0)
            if mode=='left':scores[np.arange(len(scores))%5!=4]=-np.inf
            order=np.argsort(-scores,kind='stable')[:32]
            if mode=='explore' and misses>=3:
                order=np.random.default_rng(seed*1000+n).choice(len(scores),32,replace=False)
            matches=order[(table[order][:,idx]==y[idx]).all(1)]
            misses=0 if len(matches) else misses+1
            if mode=='explore' and misses==3:memory.fill(0)
            if len(matches):
                j=matches[0]
                passed=bool(np.array_equal(table[j],y))
                if mode=='sticky':
                    for word,k in zip(words,ops[j]):
                        memory[word]=0
                        memory[word,k]=20
                if mode in ('adaptive','explore'):
                    for p,word in enumerate(words):
                        votes=Counter(ops[matches,p])
                        if len(votes)==1:
                            memory[word]*=.4
                            memory[word,ops[j,p]]+=12
            else:passed=False
            records.append([passed,bool(len(matches)),bool(np.array_equal(table[order[0]],y))])
        results[mode]=[np.sum(records[a:b],0).tolist() for a,b in [(0,300),(300,350),(350,600)]]
    return results
if __name__=='__main__':
    with ProcessPoolExecutor(5) as p:runs=list(p.map(worker,range(10)))
    for mode in runs[0]: print(mode,np.sum([r[mode] for r in runs],0))
    Path('tree-results.json').write_text(json.dumps(runs,indent=2))
