"""Replay a saved scorer, check incremental encoding and fixed-budget behavior."""
from .neural_state import BUDGET, LINE, NEAR, ROOT, batch, compile_scores, json, np, source_cases


def verify():
    ck=json.loads((ROOT/'neural_weights.json').read_text())
    w,b,v,c=map(np.asarray,ck['params'])
    assert (w.shape,b.shape,v.shape,c.shape)==((17,32),(32,),(32,),(1,))
    rng=np.random.default_rng(76231)
    plan=rng.permutation(441)[:BUDGET]
    for linear,near in enumerate((NEAR,LINE)):
        prob=compile_scores((w,b,v,c),linear)
        assert np.isfinite(prob).all()
        y=rng.random((24,441))<.12
        picks=batch(y,plan,prob,near,'long')
        # Independent forward pass on full observed maps, without packed state.
        rank=np.zeros(441)
        rank[plan]=np.arange(BUDGET,0,-1)
        for target,expected in zip(y,picks):
            memory=np.zeros(442,int)
            for step in range(BUDGET):
                if 2 not in memory:
                    j=plan[step]
                else:
                    obs=memory[near]
                    x=np.column_stack((obs==1,obs==2,np.full(441,linear)))
                    p=1/(1+np.exp(-(np.tanh(x@w+b)@v+c)))
                    j=np.argmax(np.where(memory[:441]>0,-1,p+rank*1e-10))
                assert not memory[j]
                memory[j]=1+int(target[j])
            assert np.array_equal(memory[:441]!=0,expected)
    data=json.loads((ROOT/'neural_state.json').read_text())
    _,test,hashes=source_cases()
    assert hashes==data['runs'][0]['hashes']
    order=np.linspace(0,440,BUDGET,dtype=int)
    used=batch(test,order,prob,LINE,'long')
    assert (used&test).sum()==data['runs'][0]['stats']['source/long'][2]


if __name__=='__main__':
    verify()
