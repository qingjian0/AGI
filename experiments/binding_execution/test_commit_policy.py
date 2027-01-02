"""Saved-weight verification on fresh nested controls. No loop-count input."""
from .commit_policy import Path,json,np,parse,policy,apply,oracle,ast


def audit():
    ck=json.loads(Path(__file__).with_name('commit_policy.json').read_text())
    params={k:[np.asarray(x) for x in p] for k,p in ck['runs'][0]['weights'].items()}
    totals={k:[0,0,0] for k in params}
    rng=np.random.default_rng(712345)
    for _ in range(128):
        step=int(rng.choice([2,3,7,13]))
        start=int(rng.integers(-1000,1000))
        limit=int(rng.integers(1,4000))+start
        threshold=int(rng.integers(start,limit+1))
        src=('while at < stop:\n'
             '    if at < pivot: a=b+2; b=a-5\n'
             '    if at >= pivot: a,b=b+4,a-3\n'
             f'    at=at+{step}\n')
        initial=dict(at=start,stop=limit,pivot=threshold,a=5,b=7)
        gold=oracle(src,initial)
        root=ast.parse(src).body[0]
        body=[parse(ast.unparse(stmt)) for stmt in root.body]
        guard=(root.test,False,[])
        for mode,p in params.items():
            env=initial.copy()
            for count in range(2101):
                if not policy(guard,env,p,mode): break
                for block in body:
                    env=apply(block,env,policy(block,env,p,mode))
            else:
                totals[mode][2]+=1
            totals[mode][0]+=int(env==gold)
            totals[mode][1]+=int(env['at']==gold['at'])
    return totals


if __name__=='__main__':
    results=audit()
    print(results)
    Path(__file__).with_suffix('.json').write_text(json.dumps(dict(
        seed=11001,n=128,fields=['full_state','counter','timeout'],results=results)))
